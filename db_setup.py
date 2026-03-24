import argparse
import glob
import os
from typing import List

from utils.data_generate import DataGenerator


def find_raw_files(base_dir: str, pattern: str) -> List[str]:
	search_pattern = os.path.join(base_dir, pattern)
	files = sorted(glob.glob(search_pattern, recursive=True))
	return [path for path in files if os.path.isfile(path)]



def main() -> None:

	raw_files = find_raw_files(r'/home/minh-le-vo-nhat/Documents/Minh-DUT/Ky-8-2025-2026/NLP/BTNHOM/Data/', '**/raw*')
	

	generator = DataGenerator(
		chunk_size=1500,
		chunk_overlap=200,
		min_chunk_size=200
	)

	total_points = 0
	failed_files = []

	for idx, raw_file in enumerate(raw_files, start=1):
		print(f"\n[INFO] ({idx}/{len(raw_files)}) Processing {raw_file}")

		try:
			records = generator.build_summary_embeddings_for_qdrant(
				raw_file_path=raw_file,
				collection_name='nlp_medical',
				qdrant_url=os.getenv('QDRANT_URL'),
				qdrant_api_key=os.getenv('QDRANT_API_KEY'),
			)
			total_points += len(records)
			print(f"[INFO] Upserted {len(records)} points from {raw_file}")
		except Exception as exc:
			failed_files.append((raw_file, str(exc)))
			print(f"[ERROR] Failed file {raw_file}: {exc}")

	print("\n[INFO] Completed setup")
	print(f"[INFO] Total upserted points: {total_points}")
	print(f"[INFO] Failed files: {len(failed_files)}")

	if failed_files:
		for file_path, err in failed_files:
			print(f"  - {file_path}: {err}")


if __name__ == "__main__":
	main()
