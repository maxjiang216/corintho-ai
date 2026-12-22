#include "node.h"
#include "solver.h"
#include "trainmc.h"
#include <algorithm>
#include <iostream>
#include <random>
using namespace std;
int main() {
  mt19937 gen(42);
  float X[16 * 70] = {}, V[16] = {}, P[16 * 96], x[70], p[96];
  fill_n(P, 16 * 96, 1.f / 96);
  string name;
  int n, m;
  while (cin >> name >> n) {
    Game g;
    for (int i = 0; i < n; i++) {
      cin >> m;
      g.doMove(m);
    }
    Solver sol(12);
    cout << name << " exact " << sol.solve(g, 5000);
    for (int h : {0, 48}) {
      TrainMC t(&gen, X, 16, 1, 3, 0);
      t.createRoot(g, n);
      t.set_node_solver(h, 5000);
      while (!t.doIteration(V, P)) {
      }
      Node *r = t.root();
      cout << " h=" << h << " n=" << r->num_legal_moves()
           << " WDL=" << r->won() << r->drawn() << r->lost()
           << " sum=" << t.eval();
      cout << " m=" << t.chooseMove(x, p) << " terminal=" << t.done();
    }
    cout << endl;
  }
  {
    TrainMC t(&gen, X, 3, 2, 3, 0, true);
    t.doIteration();
    P[48] = 0.5;
    P[49] = .4;
    P[0] = 999;
    V[0] = .25;
    t.doIteration(V, P);
    Node *first = t.root()->first_child();
    cout << "prior top " << first->child_id()
         << " p=" << t.root()->probability(0)
         << " other=" << first->next_sibling()->child_id() << endl;
    V[0] = -.75;
    V[1] = .5;
    t.doIteration(V, P);
    cout << "NN sum " << t.eval() << " tied choice " << t.chooseMove()
         << " child sum " << t.eval() << endl;
  }
  {
    TrainMC t(&gen, X, 1, 1, 3, 0, true);
    t.doIteration();
    t.doIteration(V, P);
    cout << "one search high prior choice " << t.chooseMove() << endl;
  }
  {
    fill_n(P, 16 * 96, 1.f / 96);
    fill_n(V, 16, 0.f);
    TrainMC t(&gen, X, 200, 4, 3, 0);
    while (!t.doIteration(V, P)) {
    }
    Node *kids[96] = {};
    for (auto q = t.root()->first_child(); q; q = q->next_sibling())
      kids[q->child_id()] = q;
    m = t.chooseMove(x, p);
    auto old = kids[m];
    cout << "reuse " << (old == t.root()) << " visits=" << t.root()->visits()
         << " parent null=" << (t.root()->parent() == nullptr);
    auto ch = t.root()->first_child();
    if (ch) {
      auto req = t.receiveOpponentMove(ch->child_id(), ch->get_game(), 2);
      cout << " reuse2=" << (ch == t.root()) << " req=" << req;
    }
    cout << endl;
  }
}
