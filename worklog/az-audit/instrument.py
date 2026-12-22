from pathlib import Path

d = Path(__file__).parent
src = Path("corintho_ai/cpp/src")
s = (
    (src / "trainer.cpp")
    .read_text()
    .replace(
        "  initialize(num_games", "  auditseed=seed;\n  initialize(num_games"
    )
    .replace(
        "          // First search",
        "          traceSeed=auditseed; traceGame=i; traceSlot=slot_of_[i];\n          // First search",
    )
)
(d / "trainer.cpp").write_text(
    "thread_local int traceSeed,traceGame,traceSlot;\n" + s
)
(d / "trainer.h").write_text(
    (src.parent / "include/trainer.h")
    .read_text()
    .replace(" public:", " public: int auditseed;")
)
s = (
    (src / "selfplayer.cpp")
    .read_text()
    .replace(
        "    int32_t choice = chooseMove();",
        """    Node *r=players_[tree(to_play_)].root();
    std::ostringstream o;
    o<<traceSeed<<" "<<traceGame<<" "<<traceSlot<<" "<<r->depth()<<" "<<to_play_<<" "<<r->known()<<" "<<r->num_legal_moves()<<" ";
    for(auto *c=r->first_child();c;c=c->next_sibling())
       o<<c->child_id()<<":"<<(c->won()?-c->visits():c->visits())<<":"<<(c->drawn()?0:c->evaluation())<<",";
    int32_t choice = chooseMove();
    printf("T %s %d\\n",o.str().c_str(),choice);""",
    )
)
(d / "selfplayer.cpp").write_text(
    "#include <sstream>\nextern thread_local int traceSeed,traceGame,traceSlot;\n"
    + s
)
s = (
    Path("pipeline/cpp/corintho_play.cpp")
    .read_text()
    .replace(
        "    trainer.writeSamples(",
        '    printf("C %d %d %d\\n",seed+g.chunk,g.games,turns);\n    trainer.writeSamples(',
    )
)
(d / "corintho_play.cpp").write_text(s)
s = "#include <cstring>\n" + Path("pipeline/cpp/corintho_play.cpp").read_text()
s = s.replace(
    "      to_play = 1 - to_play;",
    """      to_play = 1 - to_play;
      int n=trainer.num_requests(to_play);
      if(n){
        std::vector<float> required(n*70);
        trainer.writeRequests(required.data(), to_play);
        int bad=0;
        for(int i=0;i<n;i++)bad+=memcmp(required.data()+70*i,states.data()+70*i,280)!=0;
        printf("pending %d %d %d\\n",to_play,n,bad);
        if(getenv("SERVICE")){
          (to_play == 0 ? new_model : best_model)->evaluate(required.data(), n, values.data(), probs.data());
        }
      }""",
)
(d / "m/match.cpp").write_text(s)
assert s.count("int n=trainer.num_requests(to_play);") == 1
