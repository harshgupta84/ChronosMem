// Package migrations embeds the SQL schema migrations, applied in file-name order by
// internal/migrate (chronosctl migrate). Never edit a migration once applied; add a new one.
package migrations

import "embed"

//go:embed *.sql
var FS embed.FS
