"""Hide ptxas info and multicast performance advisories, retaining other diagnostics."""

import re
import sys

ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PTXAS_INFO = re.compile(r"^\s*ptxas\s+info\s*:")
PTXAS_MULTICAST_ADVISORY = re.compile(
    r"^ptxas(?:\s+.+?;)?\s+warning\s*:\s*Advisory:\s*"
    r"'\.multicast::cluster' modifier on instruction 'cp\.async\.bulk\{\.tensor\}' "
    r"should be used on \.target '[^']+' instead of \.target '[^']+' "
    r"as this feature is expected to have substantially reduced performance "
    r"on some future architectures$"
)
QUOTED_SYMBOL = re.compile(r"^\s*['\"]?_Z[^\s'\"]*['\"]?\s*$")


def filtered_lines(lines):
    symbol_follows = False
    for line in lines:
        plain = ANSI_ESCAPE.sub("", line).strip()
        if PTXAS_INFO.match(plain):
            # Some versions put the quoted mangled function on its own line.
            symbol_follows = bool(
                re.search(r"(?:in (?:the )?function|entry function)\s*$", plain)
            )
            continue
        if PTXAS_MULTICAST_ADVISORY.fullmatch(plain):
            symbol_follows = False
            continue
        if symbol_follows and QUOTED_SYMBOL.fullmatch(plain):
            symbol_follows = False
            continue
        symbol_follows = False
        yield line


if __name__ == "__main__":
    for output in filtered_lines(sys.stdin):
        sys.stdout.write(output)
        sys.stdout.flush()
