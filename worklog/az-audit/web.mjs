import fs from "node:fs"
const {CorinthoGame} = await import(process.cwd() + "/web/engine.js")
const path = import.meta.dirname + "/"
const states = fs.readFileSync(path + "x")
const masks = fs.readFileSync(path + "l")
const games = JSON.parse(fs.readFileSync(path + "games.json"))
let row = 0, bad = 0, adds = 0, omits = 0, extra = 0, ends = 0, shortest = Infinity
for (const moves of games) {
  const game = new CorinthoGame(new Int8Array(64), new Int8Array(6).fill(4), 0)
  for (let ply = 0; ply < moves.length; ply++, row++) {
    const state = new Float32Array(70)
    game.writeGameState(state)
    if (state.some((x, j) => x * 4 !== states[70 * row + j])) throw Error("state " + row)
    const web = game.legalMoveIds()
    const ref = Array.from({length: 96}, (_, m) => m)
      .filter(m => masks[row * 12 + (m >> 3)] & (1 << (m % 8)))
    const added = web.filter(m => !ref.includes(m))
    const missing = ref.filter(m => !web.includes(m))
    if (added.length + missing.length) {
      bad++
      adds += added.length
      omits += missing.length
      ends += !web.length
      if (ply < shortest) {
        shortest = ply
        console.log("path", moves.slice(0, ply).join(","), "web only", added, "oracle only", missing)
      }
    }
    // Follow the recorded line even after a disagreement, to compare identical positions.
    game.doMove(moves[ply])
  }
  if (game.legalMoveIds().length) extra++
}
console.log({row, bad, adds, omits, extra, ends})
