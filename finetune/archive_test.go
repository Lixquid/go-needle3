package finetune

import (
	"strings"
	"testing"

	"github.com/lixquid/go-needle3/model"
)

// TestInspectShippedArchive pins Inspect against the shipped archive: the
// header arithmetic (and in particular the head detection) must agree with
// what the engines and upstream's exporter say about this file, because a
// specialized variant is judged against these numbers.
func TestInspectShippedArchive(t *testing.T) {
	a, err := Inspect(model.Needle3)
	if err != nil {
		t.Fatalf("Inspect: %v", err)
	}
	t.Logf("inspected: %s", a)
	t.Logf("vocab=%d d_model=%d heads=%d/%d ctx=%d window=%d kv=%d@%d sites=%v",
		a.Vocab, a.DModel, a.NumHeads, a.NumKVHeads, a.MaxSeqLen, a.SlidingWindow, a.KVBits, a.KVWindow, a.EngramSites)
	t.Logf("cq widths=%v bytes by width=%v", a.CQWidths, a.CQBytesByWidth)

	if a.Layers != 20 {
		t.Errorf("Layers = %d, want 20", a.Layers)
	}
	if a.NumTensors != 581 {
		t.Errorf("NumTensors = %d, want 581", a.NumTensors)
	}
	if !a.HasConfidenceHead() {
		t.Errorf("Heads = %v, want the confidence head the shipped model carries", a.Heads)
	}
	if a.HeadsUndetermined {
		t.Errorf("HeadsUndetermined is set; manifest decode failed")
	}
	// The shipped file keeps the embedding and probe matrices at CQ4 while the
	// bulk of the weights are CQ2; the dominant width is what the size warning
	// must key on.
	if a.DominantCQBits != 2 {
		t.Errorf("DominantCQBits = %d, want 2 (CQ2 weights, CQ4 embedding and head)", a.DominantCQBits)
	}
	if strings.Contains(strings.Join(a.Warnings(), " "), "twice the size") {
		t.Errorf("Warnings() = %v, want no size warning for a CQ2 archive", a.Warnings())
	}
	if a.Digest == "" || len(a.Digest) != digestPrefix {
		t.Errorf("Digest = %q, want %d hex chars", a.Digest, digestPrefix)
	}
}

func TestInspectRejectsNonArchives(t *testing.T) {
	if _, err := Inspect([]byte("not a model at all, far too short")); err == nil {
		t.Fatalf("Inspect on a short buffer: want an error")
	}
	// A Needle 2 tag must be refused by name, not as "bad tag".
	buf := make([]byte, headerWords*4)
	buf[0], buf[1], buf[2], buf[3] = 0x83, 0x2A, 0xE1, 0x05
	_, err := Inspect(buf)
	if err == nil || !strings.Contains(err.Error(), "Needle 2") {
		t.Fatalf("Inspect on a Needle 2 tag = %v, want a Needle 2 error", err)
	}
}
