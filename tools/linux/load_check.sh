#!/bin/sh
# Loads one plugin against Nuke's own libraries, inside the container of build.sh: load_check.sh PLUGIN.so NUKE_LIBRARIES
# Every symbol has to be found, and the node's own start-up code runs. Nuke is not started, so no licence is used.
set -e
mkdir -p /tmp/stand_in; cd /tmp/stand_in
export LD_LIBRARY_PATH="/tmp/stand_in:$2:$2/FnUSD/lib"
# Empty stand-ins for the screen libraries that the container does not have. They are never called.
nm -D --undefined-only "$2"/libDDImage.so "$2"/libFnUsdShim*.so "$2"/FnUSD/lib/*.so 2>/dev/null | awk '$1=="U"{sub("@.*","",$2); print $2}' | sort -u |
  grep -E '^(X[A-Z][A-Za-z]+|gl[A-Z]\w+|glu[A-Z]\w+|Ice\w+|Sm[cs]\w+)$' | sed 's/.*/void &(void) {}/' > stand_in.c
for lib in $(ldd "$2"/libDDImage.so "$2"/libFnUsdShim*.so "$2"/FnUSD/lib/*.so 2>/dev/null | awk '/not found/{print $1}' | sort -u); do
  gcc -w -fPIC -shared stand_in.c -Wl,-soname,$lib -o $lib
done
cat > check.c <<'C'
#include <dlfcn.h>
#include <stdio.h>
int main(int n, char **a) {
  // Nuke has its own Python loaded before anything else.
  if (!dlopen(a[2], RTLD_LAZY | RTLD_GLOBAL)) { printf("Nuke's Python: %s\n", dlerror()); return 2; }
  if (!dlopen("libDDImage.so", RTLD_LAZY | RTLD_GLOBAL)) { printf("Nuke's library: %s\n", dlerror()); return 2; }
  if (!dlopen(a[1], RTLD_NOW)) { printf("FAILED %s: %s\n", a[1], dlerror()); return 1; }
  printf("loads with every symbol found: %s\n", a[1]); return 0;
}
C
gcc check.c -o check -ldl
./check "$1" "$(ls "$2"/libpython3.*.so.1.0 | head -1)"
