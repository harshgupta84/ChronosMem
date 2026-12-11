// Package session splits long multi-turn conversations into ordered episodes (one LLM
// call each).
//
//   - chunks never split a turn unless the turn alone exceeds the budget (then by
//     paragraph / sentence)
//   - every chunk carries the tail of the previous chunk as CONTEXT ONLY (not extracted)
//   - all chunks share the session's source_uri: DELETE /v1/sources forgets the session
package session

import (
	"regexp"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	ChunkTokens      = 1200 // target size of one episode
	MaxEpisodeTokens = 1800 // hard cap: stays under the 2048-token embedding window
	ContextTokens    = 250  // previous-chunk tail carried as context
)

// EstTokens approximates tokens as characters / 4.
func EstTokens(s string) int { return max(1, (utf8.RuneCountInString(s)+3)/4) }

// Turn is one message in a conversation.
type Turn struct {
	Role    string
	Content string
	At      *time.Time // per-turn timestamp, if known
}

// Render formats turns as "[role]: content" lines.
func Render(turns []Turn) string {
	lines := make([]string, len(turns))
	for i, t := range turns {
		lines[i] = "[" + t.Role + "]: " + strings.TrimSpace(t.Content)
	}
	return strings.Join(lines, "\n")
}

var paraSplit = regexp.MustCompile(`\n\s*\n`)

// splitSentences splits after . ! or ? followed by whitespace (Python: (?<=[.!?])\s+).
func splitSentences(s string) []string {
	var out []string
	start := 0
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		if (r == '.' || r == '!' || r == '?') && i+size < len(s) {
			j := i + size
			k := j
			for k < len(s) {
				r2, sz := utf8.DecodeRuneInString(s[k:])
				if !isSpace(r2) {
					break
				}
				k += sz
			}
			if k > j {
				out = append(out, s[start:j])
				start = k
				i = k
				continue
			}
		}
		i += size
	}
	return append(out, s[start:])
}

func isSpace(r rune) bool {
	switch r {
	case ' ', '\t', '\n', '\r', '\f', '\v':
		return true
	}
	return r > 127 && strings.ContainsRune("\u0085   　", r)
}

func runePrefix(s string, n int) (string, string) {
	i := 0
	for k := range s {
		if i == n {
			return s[:k], s[k:]
		}
		i++
	}
	return s, ""
}

func splitLongTurn(t Turn, budget int) []Turn {
	var pieces []string
	for _, para := range paraSplit.Split(strings.TrimSpace(t.Content), -1) {
		if EstTokens(para) <= budget {
			pieces = append(pieces, para)
			continue
		}
		for _, sent := range splitSentences(para) {
			for EstTokens(sent) > budget {
				var head string
				head, sent = runePrefix(sent, budget*4)
				pieces = append(pieces, head)
			}
			if sent != "" {
				pieces = append(pieces, sent)
			}
		}
	}
	var out []Turn
	buf := ""
	for _, p := range pieces {
		candidate := p
		if buf != "" {
			candidate = buf + "\n\n" + p
		}
		if buf != "" && EstTokens(candidate) > budget {
			out = append(out, Turn{Role: t.Role, Content: buf, At: t.At})
			buf = p
		} else {
			buf = candidate
		}
	}
	if buf != "" {
		out = append(out, Turn{Role: t.Role, Content: buf, At: t.At})
	}
	return out
}

// ChunkTurns packs turns greedily into turn-aligned chunks of <= budget tokens (rendered).
func ChunkTurns(turns []Turn, budget int) [][]Turn {
	var expanded []Turn
	for _, t := range turns {
		if strings.TrimSpace(t.Content) == "" {
			continue
		}
		if EstTokens(Render([]Turn{t})) > budget {
			expanded = append(expanded, splitLongTurn(t, budget-10)...)
		} else {
			expanded = append(expanded, t)
		}
	}
	var chunks [][]Turn
	var cur []Turn
	for _, t := range expanded {
		if len(cur) > 0 && EstTokens(Render(append(append([]Turn{}, cur...), t))) > budget {
			chunks = append(chunks, cur)
			cur = nil
		}
		cur = append(cur, t)
	}
	if len(cur) > 0 {
		chunks = append(chunks, cur)
	}
	return chunks
}

// ContextTail is the last turns of the previous chunk, newest last, within the budget.
func ContextTail(turns []Turn, budget int) string {
	var tail []Turn
	for i := len(turns) - 1; i >= 0; i-- {
		candidate := append([]Turn{turns[i]}, tail...)
		if len(tail) > 0 && EstTokens(Render(candidate)) > budget {
			break
		}
		tail = candidate
	}
	text := Render(tail)
	if EstTokens(text) <= budget {
		return text
	}
	n := utf8.RuneCountInString(text)
	_, rest := runePrefix(text, n-budget*4)
	return "..." + rest
}

// Chunk is one episode-to-be of a session.
type Chunk struct {
	Content    string
	OccurredAt time.Time
	Context    string // tail of the previous chunk ("" for the first)
}

// Plan turns a session into ordered chunks with their anchors and context.
func Plan(turns []Turn, sessionDate time.Time) []Chunk {
	var out []Chunk
	var prev []Turn
	for _, c := range ChunkTurns(turns, ChunkTokens) {
		occurred := sessionDate
		for _, t := range c {
			if t.At != nil {
				occurred = *t.At
				break
			}
		}
		ch := Chunk{Content: Render(c), OccurredAt: occurred}
		if prev != nil {
			ch.Context = ContextTail(prev, ContextTokens)
		}
		out = append(out, ch)
		prev = c
	}
	return out
}
