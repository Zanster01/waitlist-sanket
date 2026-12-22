# Example scenarios (sab fictional hain, koi asli ticket nahi)

Chalao repo root se:

```bash
python3 -m waitlist_sanket --wl 8   --days 30 --quota GN --season lean   --route regional
python3 -m waitlist_sanket --wl 45  --days 12 --quota GN --season peak   --route metro_metro
python3 -m waitlist_sanket --wl 120 --days 3  --quota TQ --season peak   --route metro_metro
python3 -m waitlist_sanket --wl 25  --days 20 --quota LD --season normal --route short
```

| Scenario | Andaaza | Range | Matlab |
|---|---|---|---|
| WL 8, 30 din, lean, regional | ~94% | 91–96% | Chance achha, backup phir bhi rakho |
| WL 45, 12 din, peak, metro-metro | ~20% | 13–31% | Dusra option taiyaar rakho |
| WL 120, 3 din, Tatkal, peak | bahut kam | wide | Sirf is bharose mat raho |

Numbers model ke synthetic assumptions se aate hain — asli train ka
official status hamesha IRCTC / NTES par dekho.
