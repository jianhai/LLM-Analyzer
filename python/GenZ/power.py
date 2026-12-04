from ._bridge import call


def get_energy(df, power=1000, power_breakdown=None):
    pb = power_breakdown or {"Static": 30, "Compute": 40, "Memory": 20, "Network": 10}
    return call(
        "energy",
        model_df=df,
        power=power,
        shares=[pb[k] for k in ("Static", "Compute", "Memory", "Network")],
    )
