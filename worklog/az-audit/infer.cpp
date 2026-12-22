#include "backend.h"
#include <cstdio>
#include <vector>
int main(int argc, char **argv) {
  auto b = makeBackend(argv[1], 4);
  std::vector<float> x(70 * 8192), v(8192), p(96 * 8192);
  while (int n = fread(x.data(), 280, 8192, stdin)) {
    b->evaluate(x.data(), n, v.data(), p.data());
    fwrite(v.data(), 4, n, stdout);
    fwrite(p.data(), 384, n, stdout);
  }
}
