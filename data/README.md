# Data

The datasets are **not committed** to this repository — `data/raw/` and `data/processed/` are
gitignored. A dataset is one file, named by its id:

```
data/processed/<dataset>.parquet        e.g. data/processed/2017_Chevy_Bolt.parquet
data/vehicles/<dataset>.toml            optional: per-dataset constants (see below)
```

A tree without a `session.toml` trains on `2017_Chevy_Bolt`; otherwise the session's `datasets`
list names the files it uses. You need to put them there before a session can run.

`data/vehicles/` is a convention, not something the template reads: a study whose checks or
models need per-vehicle constants (mass, drag, efficiencies from the FASTSim file) keeps them
there, where both its `train.py` and its validator checks can load them by dataset id.

## What the reference dataset is

Simulated 1 Hz drive-cycle traces for a 2017 Chevy Bolt, aggregated from point-level vehicle
dynamics up to the road-segment ("link") level. One row per link.

| column            | meaning                                                     |
| ----------------- | ----------------------------------------------------------- |
| `journey_id`      | identifies the trip a link belongs to                       |
| `link_start_time` | orders links within a journey (a time or a sequence number) |
| `speed_mph`       | average speed over the link                                 |
| `grade_percent`   | average road gradient over the link                         |
| `miles`           | link distance                                               |
| `time_seconds`    | link traversal time                                         |
| `geometry`        | link geometry, WKB, EPSG:4326                               |
| `energy_rate_gge` | **target** — energy per mile in gasoline-gallon-equivalent  |

`energy_rate_gge` can be negative for a BEV (regenerative braking).

`journey_id` and `miles` are load-bearing beyond being features: the validator needs both to
compute trip-level totals, and `contract.py` splits train from test by `journey_id` and finds
each link's previous link by `journey_id` and `link_start_time`.

## Datasets from several powertrains

`energy_rate_gge` is the one target for every powertrain, so that a session over a BEV, a hybrid
and a gasoline vehicle predicts the same quantity. Convert each source to net energy per mile in
gasoline-gallon equivalent before writing `processed/<dataset>.parquet`:

| powertrain                               | `energy_rate_gge`                            |
| ---------------------------------------- | -------------------------------------------- |
| BEV, PHEV charge-depleting               | `electric_kwh / 33.705 / miles`              |
| ICE (gasoline or diesel)                 | `fuel_gge / miles`                           |
| HEV, PHEV charge-sustaining, mild hybrid | `(fuel_gge + electric_kwh / 33.705) / miles` |

33.705 kWh per GGE is the EPA's conversion. Keep the battery term in a hybrid's sum unless the
source has already netted it into the fuel: it is small over a trip but not over a link, and it
can be negative.

Errors in GGE are not comparable across vehicles that use very different amounts of energy. The
validator therefore also reports `rmse_pct` and `trip_rmse_pct`, the same errors as a percentage
of the mean absolute actual value, and a multi-dataset session is judged on those (see
`domain.md`).

## Using your own data

Any parquet with the columns above will work. At minimum you need `journey_id`,
`link_start_time`, the columns in `contract.LINK_COLUMNS`, and the target. If your problem has a
different shape, change `contract.py` to say what a model receives, `validator/metrics.py` to
define the metrics that matter, and `domain.md` to describe the constraints — the protocol in
`program.md` follows from those and needs no edits.
