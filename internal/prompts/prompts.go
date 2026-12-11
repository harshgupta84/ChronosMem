// Package prompts holds the prompt templates as plain .md files, embedded at build time.
// Templates use {placeholder} variables.
package prompts

import (
	"embed"
	"strings"
)

//go:embed *.md
var files embed.FS

// Load returns a template's raw text.
func Load(name string) string {
	b, err := files.ReadFile(name + ".md")
	if err != nil {
		panic("prompt " + name + " missing: " + err.Error())
	}
	return string(b)
}

// Render fills {placeholders} in a single pass (values are never re-expanded).
func Render(name string, vars map[string]string) string {
	tpl := Load(name)
	var b strings.Builder
	for {
		i := strings.IndexByte(tpl, '{')
		if i < 0 {
			b.WriteString(tpl)
			break
		}
		j := strings.IndexByte(tpl[i:], '}')
		if j < 0 {
			b.WriteString(tpl)
			break
		}
		key := tpl[i+1 : i+j]
		b.WriteString(tpl[:i])
		if v, ok := vars[key]; ok {
			b.WriteString(v)
		} else {
			b.WriteString(tpl[i : i+j+1])
		}
		tpl = tpl[i+j+1:]
	}
	return strings.TrimRight(b.String(), "\n")
}
