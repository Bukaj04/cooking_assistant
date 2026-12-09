"""
Porownanie modeli jezykowych w module NLP.

Dla kazdego modelu i kazdego przepisu:
  1. generuje przepis JSON przez potok NLP i mierzy czas,
  2. porownuje wynik z plikiem wzorcowym,
  3. zapisuje wyniki kazdej proby do CSV i wypisuje podsumowanie dla modeli.

Struktura folderow:
  recipes_txt/<przepis>.txt                 - teksty wejsciowe
  nlp_ground_truths/<przepis>.json          - wzorce (przed rozszerzeniem o podkroki)
  nlp_ground_truths_final/<przepis>.json    - wzorce finalne (po rozszerzeniu, EXPAND = True)
  nlp_outputs/<przepis>__<model>__<n>.json  - wyniki modeli

Uzycie:
  python nlp_benchmark.py            # generowanie + ocena
  python nlp_benchmark.py --eval     # tylko ocena istniejacych plikow w nlp_outputs

Wzorce finalne sa przy kazdym uruchomieniu odtwarzane z wzorcow surowych aktualnym slownikiem technik,
wiec po zmianie techniques.json nie trzeba ich przebudowywac recznie.
"""
import csv
import json
import re
import statistics
import subprocess
import threading
import sys
import time
from pathlib import Path
from recipe_expander import expand_recipe
from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer
import recipe_model

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ---------------- KONFIGURACJA ----------------
MODELS = ["gemma4:e4b", "gemma4:e2b", "qwen3.5:4b", "qwen3:latest", "llama3.2:3b"]
RECIPES = ["greek_salad2", "shakshuka_1", "pico_de_gallo_1"]               # nazwy plikow
REPEATS = 3                     # ile razy kazdy model przetwarza kazdy przepis
ING_THRESHOLD = 0.75            # prog podobienstwa dla skladnikow
STEP_THRESHOLD = 0.70           # prog podobienstwa dla instrukcji krokow
EXPAND = True                   # True: ocena finalnych przepisow, po rozszerzeniu o podkroki

HERE = Path(__file__).resolve().parent
TECHNIQUES = HERE.parents[1] / "techniques.json"
DIR_TXT = HERE / "recipes_txt"
DIR_GT  = HERE / ("nlp_ground_truths_final" if EXPAND else "nlp_ground_truths")
DIR_OUT = HERE / "nlp_outputs"
CSV_OUT = HERE / "nlp_benchmark_results.csv"

embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------- MONITOR GPU ----------------
class GPUMonitor:
    """Co `interval` s odczytuje nvidia-smi: obciazenie GPU [%], VRAM [MiB], moc [W]."""
    QUERY = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
             "--format=csv,noheader,nounits"]

    def __init__(self, interval=0.5):
        self.interval, self.samples = interval, []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    @classmethod
    def read(cls):
        try:
            line = subprocess.run(cls.QUERY, capture_output=True, text=True, timeout=2).stdout
            vals = line.strip().splitlines()[0].split(",")
        except Exception:
            return None
        out = []
        for x in vals: 
            try:
                out.append(float(x))
            except ValueError:
                out.append(float("nan"))
        return out

    def _run(self):
        while not self._stop.is_set():
            v = self.read()
            if v:
                self.samples.append(v)
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def summary(self, idle_mem):
        if not self.samples:
            return {}
        util, mem, power = zip(*self.samples)
        return {"gpu_util_mean": round(statistics.mean(util), 1),
                "gpu_util_max": max(util),
                "vram_max_mb": max(mem),
                "vram_delta_mb": max(mem) - idle_mem,     # ile zajal model ponad stan spoczynkowy
                "power_mean_w": round(statistics.mean(power), 1) if not any(p != p for p in power) else ""}


def to_final(recipe):
    """Rozszerza wynik modelu o podkroki tym samym slownikiem technik co wzorzec.
    Pomija przepisy juz rozszerzone"""
    if not EXPAND:
        return recipe
    steps = recipe.get("steps") or []
    already = any(isinstance(s.get("action_ingredients"), dict) and "slices" in s["action_ingredients"]
                  for s in steps)
    if already:
        return recipe
    
    return expand_recipe(recipe, str(TECHNIQUES))


# ---------------- GENEROWANIE ----------------
def generate_all():
    
    DIR_OUT.mkdir(exist_ok=True)
    timing = {}
    idle = GPUMonitor.read()
    idle_mem = idle[1] if idle else 0.0
    print(f"VRAM w spoczynku: {idle_mem:.0f} MiB")
    for model in MODELS:
        for recipe in RECIPES:
            text = (DIR_TXT / f"{recipe}.txt").read_text(encoding="utf-8")
            for n in range(1, REPEATS + 1):
                key = (recipe, model, n)
                status, data = "ok", None
                tok_steps, tok_list = {}, {}
                with GPUMonitor() as mon:
                    t0 = time.perf_counter()
                    try:
                        steps_raw = recipe_model.standardize_recipe(recipe_model.prompt_steps, model, text)
                        tok_steps = dict(getattr(recipe_model, "last_stats", {}))
                        list_raw = recipe_model.standardize_recipe(recipe_model.prompt_list, model, text, keep_alive=0)
                        tok_list = dict(getattr(recipe_model, "last_stats", {}))
                        data = recipe_model.create_json_recipe(steps_raw, list_raw)
                    except json.JSONDecodeError:
                        status = "invalid_json"
                    except Exception as e:                # np. brak odpowiedzi modelu
                        status = f"error: {type(e).__name__}"
                    elapsed = time.perf_counter() - t0
                gpu = mon.summary(idle_mem)
                for prefix, st in (("steps", tok_steps), ("list", tok_list)):   # liczba tokenow wejscia/wyjscia
                    for k in ("prompt_tokens", "output_tokens", "tokens_per_s"):
                        if k in st:
                            gpu[f"{prefix}_{k}"] = st[k]
                timing[key] = (status, elapsed, gpu)

                out = DIR_OUT / f"{recipe}__{safe(model)}__{n}.json"
                if data is not None:
                    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                elif out.exists():
                    out.unlink()                           # usun stary wynik, zeby nie zafalszowal oceny
                print(f"{model:20s} {recipe:15s} #{n}  {status:15s} {elapsed:6.1f} s  "
                      f"GPU {gpu.get('gpu_util_mean', '-')}%  VRAM {gpu.get('vram_max_mb', '-')} MiB")
    (DIR_OUT / f"_timing_{CSV_OUT.stem}.json").write_text(
        json.dumps({"|".join(map(str, k)): v for k, v in timing.items()}, indent=2), encoding="utf-8")
    return timing


def safe(model):
    return re.sub(r"[^A-Za-z0-9.\-]", "_", model)


def load_timing():
    f = DIR_OUT / f"_timing_{CSV_OUT.stem}.json"
    if not f.exists():
        return {}
    raw = json.loads(f.read_text(encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        r, m, n = k.split("|")
        v = list(v) + [{}] * (3 - len(v))
        out[(r, m, int(n))] = tuple(v)
    return out


# ---------------- OCENA ----------------
def match(gt_texts, test_texts, threshold):
    """Dopasowanie wegierskie na podstawie podobienstwa zdan. Zwraca liste par indeksow."""
    if not gt_texts or not test_texts:
        return []
    sim = embedder.similarity(embedder.encode(gt_texts), embedder.encode(test_texts)).cpu().numpy()
    rows, cols = linear_sum_assignment(-sim)
    return [(r, c) for r, c in zip(rows, cols) if sim[r][c] >= threshold]


def prf(tp, n_test, n_gt):
    p = tp / n_test if n_test else 0.0
    r = tp / n_gt if n_gt else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def actions_of(steps):
    """Para (klasa YOLO, czynnosc) z kazdego kroku; obsluguje slownik i liste."""
    out = []
    for s in steps:
        ai = s.get("action_ingredients") or []
        items = [ai] if isinstance(ai, dict) else ai
        for a in items:
            if isinstance(a, dict) and a.get("yolo_class"):
                out.append((a.get("yolo_class"), a.get("action")))
    return out


def evaluate(gt, test):
    """Oblicza wyniki modeli"""
    res = {}
    # skladniki
    g_ing, t_ing = gt.get("ingredients") or [], test.get("ingredients") or []
    tp = len(match(g_ing, t_ing, ING_THRESHOLD))
    res["ing_P"], res["ing_R"], res["ing_F1"] = prf(tp, len(t_ing), len(g_ing))

    # kroki: dopasowanie tresci instrukcji
    g_st, t_st = gt.get("steps") or [], test.get("steps") or []
    pairs = match([s.get("user_instruction", "") for s in g_st],
                  [s.get("user_instruction", "") for s in t_st], STEP_THRESHOLD)
    res["step_P"], res["step_R"], res["step_F1"] = prf(len(pairs), len(t_st), len(g_st))
    res["n_steps_gt"], res["n_steps_test"] = len(g_st), len(t_st)

    # atrybuty dopasowanych krokow
    if pairs:
        res["mode_acc"] = sum(g_st[r].get("assistance_mode") == t_st[c].get("assistance_mode")
                              for r, c in pairs) / len(pairs)
        res["timer_acc"] = sum(g_st[r].get("timer_duration_sec") == t_st[c].get("timer_duration_sec")
                               for r, c in pairs) / len(pairs)
    else:
        res["mode_acc"] = res["timer_acc"] = 0.0

    # pary (klasa YOLO, czynnosc) w calym przepisie, dokladne dopasowanie
    g_a, t_a = actions_of(g_st), actions_of(t_st)
    remaining, tp_a = t_a.copy(), 0
    for a in g_a:
        if a in remaining:
            tp_a += 1
            remaining.remove(a)
    res["act_P"], res["act_R"], res["act_F1"] = prf(tp_a, len(t_a), len(g_a))
    return res


METRICS = ["ing_F1", "step_F1", "mode_acc", "timer_acc", "act_F1", "time_s",
           "gpu_util_mean", "vram_max_mb"]


def arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def rebuild_final_gts():
    """Odtwarza wzorce finalne z surowych aktualnym slownikiem technik."""
    if not EXPAND:
        return
    DIR_GT.mkdir(exist_ok=True)
    
    for recipe in RECIPES:
        raw = json.loads((Path(HERE / "nlp_ground_truths") / f"{recipe}.json").read_text(encoding="utf-8"))
        final = expand_recipe(raw, str(TECHNIQUES))
        (DIR_GT / f"{recipe}.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Odtworzono wzorce finalne ({len(RECIPES)}) slownikiem {TECHNIQUES}")


def main():
    global MODELS, RECIPES, CSV_OUT
    if arg("--recipes"):
        RECIPES = arg("--recipes").split(",")
    if arg("--models"):
        MODELS = arg("--models").split(",")
    if arg("--csv"):
        CSV_OUT = Path(arg("--csv"))

    rebuild_final_gts()

    timing = load_timing() if "--eval" in sys.argv else generate_all()
    rows = []
    for model in MODELS:
        for recipe in RECIPES:
            gt = json.loads((DIR_GT / f"{recipe}.json").read_text(encoding="utf-8"))
            for n in range(1, REPEATS + 1):
                status, elapsed, gpu = timing.get((recipe, model, n), ("ok", None, {}))
                f = DIR_OUT / f"{recipe}__{safe(model)}__{n}.json"
                row = {"model": model, "recipe": recipe, "run": n,
                       "time_s": round(elapsed, 2) if elapsed is not None else "", **(gpu or {})}
                if not f.exists():
                    row["status"] = status if status != "ok" else "missing"
                else:
                    test = json.loads(f.read_text(encoding="utf-8"))
                    try:
                        test = to_final(test)
                    except Exception as e:
                        row["status"] = f"expand_error: {type(e).__name__}"
                        rows.append(row)
                        continue
                    row["status"] = "ok" if test.get("steps") else "empty_steps"
                    row.update({k: round(v, 4) if isinstance(v, float) else v
                                for k, v in evaluate(gt, test).items()})
                rows.append(row)

    # zapis wszystkich prob
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "recipe", "run", "status"), k))
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nZapisano: {CSV_OUT}")

    # podsumowanie dla modeli
    print(f"\n{'model':20s} {'udane':>7s}  " + "  ".join(f"{m:>14s}" for m in METRICS))
    for model in MODELS:
        mr = [r for r in rows if r["model"] == model]
        ok = [r for r in mr if r["status"] == "ok"]
        cells = []
        for m in METRICS:
            vals = [r[m] for r in ok if isinstance(r.get(m), (int, float))]
            if not vals:
                cells.append(f"{'-':>14s}")
            else:
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                cells.append(f"{statistics.mean(vals):7.3f} ({sd:.3f})")
        print(f"{model:20s} {len(ok):3d}/{len(mr):<3d}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
