from __future__ import annotations

import time

import ingestion
import bronze_to_silver
import silver_to_gold


def main() -> None:
    started = time.perf_counter()
    print("=" * 78)
    print("RETAILPULSE PIPELINE DAG")
    print("ingestion -> bronze_to_silver -> silver_to_gold")
    print("=" * 78)

    ingestion.main()
    bronze_to_silver.main()
    silver_to_gold.main()

    print("\n" + "=" * 78)
    print("PIPELINE COMPLETED")
    print(f"TOTAL ELAPSED - {time.perf_counter() - started:.2f} seconds")
    print("=" * 78)


if __name__ == "__main__":
    main()
