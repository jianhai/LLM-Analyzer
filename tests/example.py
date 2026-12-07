from GenZ import decode_modeling, get_configs
from GenZ.power import get_energy

model = get_configs("meta-llama/meta-llama-3.1-8b")
out = decode_modeling(model=model, system_name="H100_GPU", batch_size=8,
                      input_tokens=2048, output_tokens=256, Bb=1)
print(out["Latency"], out["Throughput"])
print(out["Runtime_breakdown"].to_dict())
print(out["summary_table"].to_string(index=False))
print(get_energy(out["model_df"]))

