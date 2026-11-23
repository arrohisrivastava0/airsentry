"""Lists the features furthest from normal during each alert hour."""
import pandas as pd


def explain(scored, models, features, top=3):
    train = scored.is_train
    z = (scored[features] - scored.loc[train, features].mean()) \
        / scored.loc[train, features].std().replace(0, 1)
    rows = []
    for m in models:
        for i in scored.index[scored[f"{m}_alert"]]:
            worst = z.loc[i].abs().nlargest(top).index
            rows += [{"model": m, "available_at": scored.at[i, "available_at"],
                      "rank": r, "feature": f, "z_score": round(z.at[i, f], 2)}
                     for r, f in enumerate(worst, 1)]
    return pd.DataFrame(rows, columns=["model", "available_at", "rank",
                                       "feature", "z_score"])
