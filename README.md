# 🚂 WaitlistSanket

**Waitlist number + journey tak ke din + quota/season/route →
confirmation chance ka andaaza, honest uncertainty range ke saath.**

Crores log waitlist ki ummeed par travel plan karte hain, lekin koi
transparent probability model nahi hai — sirf PNR status hai.
WaitlistSanket ek chhota, explainable logistic-regression model hai jo
chance ke saath-saath ye bhi batata hai ki *kyun* — aur kitna uncertain hai.

> ⚠️ **Pehle ye padho:** Is project mein **koi asli Indian Railways /
> IRCTC data nahi hai, aur koi scraping nahi hui.** Model ek
> clearly-labelled **synthetic (banaye hue) dataset** par train hua hai,
> jisme waitlist behaviour ke baare mein hand-chosen assumptions hain.
> Output ek seekhne/planning ke liye andaaza hai — official prediction
> ya guarantee bilkul nahi. Asli status hamesha IRCTC / NTES par dekho.

## Demo

```bash
python3 -m waitlist_sanket --wl 45 --days 12 --quota GN --season peak --route metro_metro
```

```text
WL 45 | 12 din bache | quota GN | peak season | metro_metro route
Confirmation chance (andaaza): 20%  (uncertainty range 13%–31%)
Verdict: Chance kam hai — dusra option taiyaar rakho
Kyun:
  - Waitlist number: chance ghatata hai (−) — WL 45 — number jitna bada, chance utna kam
  - Journey tak ke din: madad karta hai (+) — 12 din bache hain — zyada din matlab zyada cancellations ka mauka
  - Quota: lagbhag neutral — GN (General)
  - Season: chance ghatata hai (−) — Peak (festival/summer)
  - Route type: chance ghatata hai (−) — Metro-to-metro (high demand)
⚠️  Ye sirf ek andaaza hai, guarantee nahi. Model synthetic (banaye hue) data par train hua hai, asli IRCTC/Railways data par nahi. ...
```

Aur scenarios: [`examples/scenarios.md`](examples/scenarios.md) ·
Browser demo: [`demo.html`](demo.html) (single file, offline, wahi coefficients).

| Scenario | Andaaza | Range |
|---|---|---|
| WL 8, 30 din, lean, regional | ~94% | 91–96% |
| WL 45, 12 din, peak, metro-metro | ~20% | 13–31% |
| WL 120, 3 din, Tatkal, peak | ~2% | 1–4% |

## Usage

```bash
git clone https://github.com/Zanster01/waitlist-sanket.git
cd waitlist-sanket

python3 -m waitlist_sanket --wl 45 --days 12 --quota GN --season peak --route metro_metro
python3 -m waitlist_sanket --wl 8 --days 30 --json
python3 -m waitlist_sanket --train      # synthetic data par dobara train karo
python3 -m waitlist_sanket --evaluate   # held-out synthetic metrics
```

- `--quota`: `GN` General · `TQ` Tatkal · `PQ` Pooled · `RL` Remote
  location · `LD` Ladies · `SS` Senior citizen
- `--season`: `lean` · `normal` · `peak` (festival/summer)
- `--route`: `regional` · `short` · `long_haul` · `metro_metro`

Library ki tarah:

```python
from waitlist_sanket import predict
p = predict(45, 12, "GN", "peak", "metro_metro")
print(p.probability, p.low, p.high, p.verdict)
```

## Model kaise bana (transparent, reproducible)

1. **Synthetic generator** (`synthetic.py`): 6,000 fictional journeys,
   seed 42. Waitlist log-uniform (1–300), din 0–90, quota/season/route
   weighted random. Outcome ek *assumed* true-logit se Bernoulli sample:
   bada WL chance ghatata hai, zyada din madad karte hain (saturating),
   Tatkal/peak/metro-metro mushkil, lean/Ladies/Senior aasan.
   Sample rows: `examples/synthetic_sample.csv` (har row mein `synthetic=True`).
2. **Feature engineering**: `log(waitlist)`, dinon ka saturation
   `1-exp(-days/22)` (din 2→12, din 70→80 se zyada matter karta hai),
   dono ka interaction, quota/season/route one-hot.
3. **Training**: IRLS (Newton) logistic regression, pure stdlib —
   koi scikit-learn nahi. Fitted coefficients `model.py` mein embedded
   hain; ek test verify karta hai ki embedded = dobara train kiye hue.
4. **Uncertainty range**: logit par ±band, jo extreme inputs
   (WL > 150, Tatkal, peak, chart ke bilkul paas) par chauda ho jata hai.
   Ye model-uncertainty band hai, asli data ka confidence interval nahi.

### Held-out synthetic metrics (seed 123, n=2000)

```text
AUC 0.843 · Brier 0.138 · log-loss 0.428
Calibration: predicted 0.95 → observed 0.958 (top bin, n=616)
             predicted 0.45 → observed 0.542 (mid bin — yahin sabse zyada uncertainty hai)
```

Ye numbers sirf ye sabit karte hain ki pipeline apni hi assumptions par
calibrated hai. **Ye asli trains par accuracy ka saboot nahi hain** —
aur README mein inhe waisa dikhaya bhi nahi gaya hai. Yahi imaandaari
is project ka point hai.

## Honest limitations

- **Synthetic data = assumptions, sach nahi.** Asli confirmation
  cancellations, chart preparation, quota release, train/class, aur
  us din ki demand par nirbhar karti hai — model inme se kuch nahi dekhta.
- Class (SL/3AC/2AC/CC), train popularity, day-of-week, RAC vs WL ka
  farq — abhi model mein nahi hain.
- Quota codes illustrative hain; har train par har quota hota bhi nahi.
- 94% ka matlab "pakka confirm" nahi hai — range aur backup plan
  hamesha saath rakho, khaas karke zaroori yatra ke liye.

## Roadmap (bina scraping ke)

- User-contributed, anonymised outcome dataset (opt-in, koi PNR nahi)
  par model ko dobara calibrate karna
- Class + day-of-week features, route-wise models
- Calibration chart demo.html mein

## Tests

15 unit tests (monotonicity, saturation, validation, training
reproducibility, CLI): `python3 -m unittest discover -s tests -v`

## License

MIT — see [LICENSE](LICENSE). Built by **Tushar Parihar (Zanster01)**.
Not affiliated with Indian Railways or IRCTC.
