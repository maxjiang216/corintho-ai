#include "game.h"
#include "solver.h"
#include <iostream>
using namespace std;
int main() {
  Solver s(18);
  int b[64], p[6], y, n = 0, bad = 0, cap = 0;
  while (cin >> y) {
    for (int &i : b) {
      cin >> i;
      i /= 4;
    }
    for (int &i : p)
      cin >> i;
    Game g(b, 0, p);
    int v = s.solve(g, 5000000);
    if (v == Solver::kUnknown)
      cap++;
    else if (v != y)
      bad++;
    n++;
  }
  cout << "checked " << n << " bad " << bad << " capped " << cap << endl;
}
