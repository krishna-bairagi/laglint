# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on `krishna-bairagi/laglint` rather than opening a public issue.

## Security Guarantees

- **Non-executing static linter:** `laglint lint` parses files strictly via `ast.parse` and `tokenize.open`; it never imports or executes scanned Python code.
- **XSS-safe HTML/SVG reporting:** Every user-supplied target name, check summary, and metric string is escaped via `html.escape(..., quote=True)`.
- **Safe standalone witness generation:** `emit_standalone_reproducer` uses JSON/literal serialization and never interpolates untrusted strings into executable Python expressions.
