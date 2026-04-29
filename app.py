from fastapi import FastAPI
from agents.vectorstore import VectorStore
from agents.parser import parse_query
from agents.scoring import score
from agents.reasoning import explain

app = FastAPI()
store = VectorStore()

@app.get("/query")
def query(q: str):

    parsed = parse_query(q)
    results = store.search(q)

    final = []

    for r in results:
        s, d = score(r, parsed)
        r["final_score"] = s
        r["details"] = d
        final.append(r)

    final = sorted(final, key=lambda x: x["final_score"], reverse=True)

    best = final[0]
    second = final[1] if len(final) > 1 else final[0]

    explanation = explain(best, second)

    return {
        "best": best,
        "results": final,
        "explanation": explanation
    }