import json, sys, re
sys.stdout.reconfigure(encoding="utf-8")
M = json.load(open("sel/map.json")); EP = json.load(open("ep_words.json", encoding="utf-8")); WS = json.load(open("sel/w_sel.json", encoding="utf-8"))
out = [w for w in EP if not any(a <= w["s"] <= b for a, b, o in M)]
for a, b, o in M:
    for w in WS:
        if o <= w["s"] < o + (b - a) - 0.05:
            out.append({"w": w["w"], "s": round(w["s"] - o + a, 3), "e": round(min(w["e"], o + b - a) - o + a, 3)})
FIX = {"Filipe": "Felipe", "Virgina": "Virgínia", "pegar": "pegaria"}
for w in out:
    k = re.sub(r"[^\wÀ-ú]", "", w["w"])
    if k in FIX: w["w"] = w["w"].replace(k, FIX[k])
out.sort(key=lambda w: w["s"]); json.dump(out, open("words_fix.json", "w", encoding="utf-8"), ensure_ascii=False)
for a, b in [(1615, 1641), (1748, 1792), (1805, 1818), (1836, 1846), (8297, 8333), (8381, 8426)]:
    print("==", a); print(" ".join("%s[%.2f]" % (w["w"], w["s"]) for w in out if a <= w["s"] <= b))
# correções pontuais: (tempo aprox, palavra antiga) -> nova ("" apaga)
REP = [(8387.93,"Eu","que eu"),(8388.01,"me",""),(8388.01,"correspondo","respondo,"),(8404.79,"o",""),(8404.87,"meu",""),(8404.97,"aí,","..."),(8405.35,"pessoal.",""),
       (8409.55,"Caralho,","C*ralho,"),(8410.13,"na",""),(8410.25,"onda.","louco."),(8429.71,"vocês","tô"),(8429.73,"mostraram","passando"),(8323.46,"Ló!",""),(1836.38,None,"Ela")]
out2 = []
for w in out:
    r = next((x for x in REP if abs(w["s"] - x[0]) < 0.02 and (x[1] is None or w["w"] == x[1])), None)
    if r is None: out2.append(w)
    elif r[2]: w["w"] = r[2]; out2.append(w)
for t, e, x in [(1842.98, 1843.44, "Você"), (1843.44, 1844.02, "vai"), (1844.02, 1844.52, "chorar.")]:
    out2 = [w for w in out2 if not (t - 0.05 <= w["s"] < e)] + [{"w": x, "s": t, "e": e}]
out2.sort(key=lambda w: w["s"]); json.dump(out2, open("words_fix.json", "w", encoding="utf-8"), ensure_ascii=False)
print("fix ok", len(out2))
