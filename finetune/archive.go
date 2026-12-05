package finetune

// Reading a .cact without loading a model.
//
// The archive has no metadata section and no tensor names: 48 header words, a
// codebook, then a positional directory of 44-byte records, then the blobs and
// the tokenizer. A specialized variant produced by `cactus build` therefore
// says nothing about itself beyond geometry — which layer count, which
// quantisation width, whether the calibration head survived — and those three
// are exactly what decides whether the file behaves like the base model in a
// Go binary. Inspect reads the header and directory only (a few tens of KB),
// so a build step can check a freshly trained artefact without paying a model
// load, and a cgo-only user can check one without the pure engine at all.

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"strings"
)

// Archive tags. The tag is the format contract: there is no version field, so
// an archive of another generation is refused rather than guessed at.
const (
	TagNeedle3 uint32 = 0x05E12A84
	TagNeedle2 uint32 = 0x05E12A83
)

// dtype codes used by a directory record.
const (
	dtypeFP16 = 1
	dtypeFP32 = 2
	dtypeCQ   = 3
	dtypeRAW  = 4
)

// headKind codes from the archive's heads.manifest.
const (
	headEmbedding  = 1
	headConfidence = 2
	headRouter     = 3
)

const (
	headerWords   = 49
	recordLen     = 44
	dtypeCount    = 5
	digestPrefix  = 12
	maxHeaderScan = 1 << 20 // a directory beyond this many records is nonsense
)

// Archive is what a .cact header and directory say about itself.
type Archive struct {
	// Label names the file or byte slice in messages; empty for a slice.
	Label string
	// Bytes is the archive size; Digest is the leading hex of its SHA-256,
	// enough to tell two builds of the same recipe apart.
	Bytes  int
	Digest string

	Tag        uint32
	NumTensors int

	// Geometry that matters when choosing or checking a variant.
	Layers        int
	Vocab         int
	OutVocab      int
	DModel        int
	NumHeads      int
	NumKVHeads    int
	MaxSeqLen     int
	SlidingWindow int
	KVWindow      int
	KVBits        int
	EngramSites   []int

	// Quantisation summary, read from the directory rather than assumed. A
	// local `cactus build --lora` writes every weight at CQ4 where the shipped
	// model writes them at CQ2, which is the whole of the size difference —
	// and since the shipped archive already carries its embedding and probe
	// matrices at CQ4, the width that matters is the one covering the bulk of
	// the bytes, so DominantCQBits reports that rather than the maximum.
	DominantCQBits int
	CQWidths       []int // every CQ width present, ascending
	CQBytesByWidth map[int]int64
	BytesByType    [dtypeCount]int64

	// Heads lists the optional heads the archive carries, by kind
	// ("confidence", "embedding", "router"). A locally fine-tuned archive
	// carries none: upstream drops the confidence head because LoRA does not
	// train it, and confidence then reports as absent.
	Heads []string
	// HeadsUndetermined is set when the tensor arithmetic did not come out
	// clean, so Heads may be incomplete.
	HeadsUndetermined bool
}

// Inspect reads a .cact image from memory, the same form Options.Weights
// takes.
func Inspect(data []byte) (Archive, error) { return inspect(data, "") }

// InspectFile reads a .cact from disk.
func InspectFile(path string) (Archive, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Archive{}, fmt.Errorf("finetune: read %s: %w", path, err)
	}
	a, err := inspect(data, path)
	if err != nil {
		return Archive{}, fmt.Errorf("%s: %w", path, err)
	}
	return a, nil
}

func inspect(data []byte, label string) (Archive, error) {
	if len(data) < headerWords*4 {
		return Archive{}, fmt.Errorf("finetune: not a .cact: %d bytes is shorter than the header", len(data))
	}
	h := func(i int) uint32 { return binary.LittleEndian.Uint32(data[4*i:]) }
	a := Archive{
		Label:      label,
		Bytes:      len(data),
		Tag:        h(0),
		NumTensors: int(h(1)),
		KVWindow:   int(h(3)),
		KVBits:     int(h(4)),
		Vocab:      int(h(5)),
		OutVocab:   int(h(6)),
		DModel:     int(h(7)),
		NumHeads:   int(h(8)),
		NumKVHeads: int(h(9)),
		Layers:     int(h(10)),
		MaxSeqLen:  int(h(13)),
		// h(11) qk_head_dim, h(12) v_head_dim, h(14) hada_n, h(15) mhc_lanes,
		// h(17)/(18) the global-attention mask and h(19)..h(25) the engram
		// geometry are read by the engines, not surfaced here.
		SlidingWindow: int(h(16)),
	}
	if a.Tag == TagNeedle2 {
		return a, fmt.Errorf("finetune: Needle 2 archive (tag 0x%08X), Needle 3 required", a.Tag)
	}
	if a.Tag != TagNeedle3 {
		return a, fmt.Errorf("finetune: bad .cact tag 0x%08X", a.Tag)
	}
	if a.NumTensors <= 0 || a.NumTensors > maxHeaderScan {
		return a, fmt.Errorf("finetune: implausible tensor count %d", a.NumTensors)
	}

	// Codebook, then the directory.
	codebookLen := int(h(2))
	if codebookLen < 0 || codebookLen > maxHeaderScan {
		return a, fmt.Errorf("finetune: implausible codebook length %d", codebookLen)
	}
	dirOff := headerWords*4 + codebookLen*4
	dirEnd := dirOff + a.NumTensors*recordLen
	if dirEnd > len(data) {
		return a, fmt.Errorf("finetune: directory overruns the archive (%d bytes needed, %d present)", dirEnd, len(data))
	}

	// Directory scan: sizes by dtype, and CQ bytes grouped by width.
	cqBytes := map[int]int64{}
	for i := 0; i < a.NumTensors; i++ {
		r := data[dirOff+i*recordLen:]
		dt := r[0]
		nbytes := int(binary.LittleEndian.Uint64(r[28:]))
		bits := binary.LittleEndian.Uint32(r[40:])
		if dt < dtypeCount {
			a.BytesByType[dt] += int64(nbytes)
		}
		if dt == dtypeCQ {
			cqBytes[int(bits)] += int64(nbytes)
		}
	}

	for _, bits := range []int{1, 2, 3, 4, 5} {
		if n, ok := cqBytes[bits]; ok {
			a.CQWidths = append(a.CQWidths, bits)
			if a.CQBytesByWidth == nil {
				a.CQBytesByWidth = map[int]int64{}
			}
			a.CQBytesByWidth[bits] = n
			if n > cqBytes[a.DominantCQBits] {
				a.DominantCQBits = bits
			}
		}
	}

	// Engram sites are recorded after the orders in the header; read them the
	// way the engines do, so a sliced archive reports the sites that survived.
	nOrders := int(h(26))
	if nOrders >= 0 && nOrders <= 4 {
		nSites := int(h(31))
		if nSites >= 0 && nSites <= 16 {
			for i := 0; i < nSites; i++ {
				a.EngramSites = append(a.EngramSites, int(h(32+i)))
			}
		}
	}

	// Heads: the fixed layout is one embedding tensor, Layers×27 per-block
	// tensors, the ladder/engram stacks, one final norm, then zero or more
	// heads of a manifest plus six tensors each, then the tokenizer blob.
	// Anything left over that is not a multiple of a head is a format surprise,
	// so it is flagged rather than guessed away.
	base := 1 + 27*a.Layers + 9 + 2 + 4*len(a.EngramSites) + 1
	extra := a.NumTensors - base - 1 // -1 for the trailing tokenizer record
	switch {
	case extra == 0:
		// No heads: what a local `cactus build --lora` produces.
	case extra > 0 && extra >= 7:
		// The manifest sits at index base; read its kind codes when it is
		// where the arithmetic says it should be.
		a.Heads = readHeads(data, dirOff, base)
		if len(a.Heads) == 0 {
			a.HeadsUndetermined = true
		}
	default:
		a.HeadsUndetermined = true
	}

	sum := sha256.Sum256(data)
	a.Digest = hex.EncodeToString(sum[:])[:digestPrefix]
	return a, nil
}

// readHeads decodes the heads.manifest FP16 vector at directory index idx.
func readHeads(data []byte, dirOff, idx int) []string {
	if idx < 0 || dirOff+idx*recordLen+recordLen > len(data) {
		return nil
	}
	r := data[dirOff+idx*recordLen:]
	if r[0] != dtypeFP16 {
		return nil
	}
	off := binary.LittleEndian.Uint64(r[20:])
	nbytes := binary.LittleEndian.Uint64(r[28:])
	if nbytes%2 != 0 || int(off+nbytes) > len(data) {
		return nil
	}
	var out []string
	for i := 0; i < int(nbytes)/2; i++ {
		code := int(fp16to32(binary.LittleEndian.Uint16(data[int(off)+2*i:])))
		switch code {
		case headEmbedding:
			out = append(out, "embedding")
		case headConfidence:
			out = append(out, "confidence")
		case headRouter:
			out = append(out, "router")
		}
	}
	return out
}

// fp16to32 is the minimal half-float decode the manifest needs (small integers).
func fp16to32(b uint16) float32 {
	sign := uint32(b&0x8000) << 16
	exp := uint32(b>>10) & 0x1F
	mant := uint32(b & 0x3FF)
	switch exp {
	case 0:
		return math.Float32frombits(sign)
	case 0x1F:
		return math.Float32frombits(sign | 0xFF<<23 | mant<<13)
	default:
		return math.Float32frombits(sign | (exp+127-15)<<23 | mant<<13)
	}
}

// HasConfidenceHead reports whether the archive carries the calibrated head.
// Without it the cgo engine reports no confidence at all, so routing on the
// score needs the base model or a platform fine-tune.
func (a Archive) HasConfidenceHead() bool {
	for _, h := range a.Heads {
		if h == "confidence" {
			return true
		}
	}
	return false
}

// Headless reports a fine-tuned archive with no optional head at all.
func (a Archive) Headless() bool { return len(a.Heads) == 0 && !a.HeadsUndetermined }

// Size returns the archive size in bytes.
func (a Archive) Size() int64 { return int64(a.Bytes) }

// HumanSize renders the size as MiB with one decimal.
func (a Archive) HumanSize() string {
	return fmt.Sprintf("%.1f MB", float64(a.Bytes)/(1024*1024))
}

// String renders the one-line identity a build log wants.
func (a Archive) String() string {
	var b strings.Builder
	name := a.Label
	if name == "" {
		name = "weights"
	}
	fmt.Fprintf(&b, "%s: %d layers, CQ%d, %s, %d tensors", name, a.Layers, a.DominantCQBits, a.HumanSize(), a.NumTensors)
	if len(a.Heads) > 0 {
		fmt.Fprintf(&b, ", head: %s", strings.Join(a.Heads, "+"))
	} else if a.HeadsUndetermined {
		b.WriteString(", head: unknown")
	} else {
		b.WriteString(", no head")
	}
	return b.String()
}

// Warnings lists what a builder should know before compiling an archive in:
// that a CQ4 fine-tune is roughly twice the shipped CQ2 file, and that a head
// dropped means Response.Confidence is no longer calibrated.
func (a Archive) Warnings() []string {
	var out []string
	switch {
	case a.DominantCQBits >= 4:
		out = append(out, fmt.Sprintf(
			"weights are CQ%d, not the shipped CQ2: a local `cactus build` always exports at 4 bits, "+
				"so this file is roughly twice the size of a CQ2 archive of the same depth "+
				"(only the platform path post-trains to 2 bits)", a.DominantCQBits))
	case a.DominantCQBits == 0 && len(a.CQWidths) == 0:
		out = append(out, "no CQ tensors found: is this really a Needle 3 archive?")
	}
	if len(a.Heads) == 0 && !a.HeadsUndetermined {
		out = append(out, "no confidence head: Response.Confidence is an estimate in the pure engine "+
			"and absent through cgo, so route on Eval instead of the score")
	}
	return out
}
