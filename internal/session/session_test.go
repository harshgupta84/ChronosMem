package session

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func turns(n, size int) []Turn {
	out := make([]Turn, n)
	for i := range out {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		out[i] = Turn{Role: role, Content: fmt.Sprintf("turn %d ", i) + strings.Repeat("x", size)}
	}
	return out
}

func flatten(cs [][]Turn) []Turn {
	var out []Turn
	for _, c := range cs {
		out = append(out, c...)
	}
	return out
}

func TestShortSessionIsOneChunk(t *testing.T) {
	ts := turns(4, 50)
	if got := ChunkTurns(ts, ChunkTokens); !reflect.DeepEqual(got, [][]Turn{ts}) {
		t.Fatal(got)
	}
}

func TestChunksRespectBudgetAndOrder(t *testing.T) {
	ts := turns(60, 300)
	cs := ChunkTurns(ts, 1200)
	if len(cs) < 2 {
		t.Fatal("expected several chunks")
	}
	for _, c := range cs {
		if EstTokens(Render(c)) > 1200 {
			t.Fatal("over budget")
		}
	}
	if !reflect.DeepEqual(flatten(cs), ts) {
		t.Fatal("lost or reordered turns")
	}
}

func TestOversizedTurnSplitKeepsRole(t *testing.T) {
	var paras []string
	for i := range 6 {
		paras = append(paras, fmt.Sprintf("Paragraph %d. ", i)+strings.Repeat("word ", 300))
	}
	cs := ChunkTurns([]Turn{{Role: "user", Content: strings.Join(paras, "\n\n")}}, 1200)
	if len(cs) < 2 {
		t.Fatal("not split")
	}
	for _, c := range cs {
		if EstTokens(Render(c)) > 1200 {
			t.Fatal("over budget")
		}
		for _, x := range c {
			if x.Role != "user" {
				t.Fatal("role lost")
			}
		}
	}
}

func TestGiantSentenceHardSplit(t *testing.T) {
	cs := ChunkTurns([]Turn{{Role: "user", Content: strings.Repeat("a", 20000)}}, 1200)
	total := 0
	for _, c := range cs {
		if EstTokens(Render(c)) > 1200 {
			t.Fatal("over budget")
		}
		for _, x := range c {
			total += len(x.Content)
		}
	}
	if total != 20000 {
		t.Fatal("lost characters", total)
	}
}

func TestEmptyTurnsDropped(t *testing.T) {
	got := ChunkTurns([]Turn{{Role: "user", Content: "  "}, {Role: "user", Content: "hi"}}, ChunkTokens)
	if !reflect.DeepEqual(got, [][]Turn{{{Role: "user", Content: "hi"}}}) {
		t.Fatal(got)
	}
}

func TestChunkBudgetUnderEmbeddingCap(t *testing.T) {
	for _, c := range ChunkTurns(turns(100, 500), ChunkTokens) {
		if EstTokens(Render(c)) > MaxEpisodeTokens {
			t.Fatal("over cap")
		}
	}
}

func TestContextTail(t *testing.T) {
	ts := turns(20, 300)
	tail := ContextTail(ts, ContextTokens)
	if EstTokens(tail) > ContextTokens || !strings.HasSuffix(tail, Render(ts[len(ts)-1:])) {
		t.Fatal(tail)
	}
	if got := ContextTail([]Turn{{Role: "user", Content: strings.Repeat("z", 10000)}}, ContextTokens); EstTokens(got) > ContextTokens+1 {
		t.Fatal(EstTokens(got))
	}
}

func TestSentenceSplit(t *testing.T) {
	got := splitSentences("One. Two!  Three? Four")
	if !reflect.DeepEqual(got, []string{"One.", "Two!", "Three?", "Four"}) {
		t.Fatal(got)
	}
}
