import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from qdrant_client import QdrantClient


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Export all points from a Qdrant collection to a JSON file."
	)
	parser.add_argument(
		"--collection",
		default="nlp_medical",
		help="Qdrant collection name to export (default: nlp_medical).",
	)
	parser.add_argument(
		"--output",
		default="./Data/qdrant_export.json",
		help="Output JSON file path (default: ./Data/qdrant_export.json).",
	)
	parser.add_argument(
		"--qdrant-url",
		default=None,
		help="Qdrant URL. If omitted, uses QDRANT_URL from environment.",
	)
	parser.add_argument(
		"--qdrant-api-key",
		default=None,
		help="Qdrant API key. If omitted, uses QDRANT_API_KEY from environment.",
	)
	parser.add_argument(
		"--batch-size",
		type=int,
		default=512,
		help="Number of points fetched per scroll call (default: 512).",
	)
	parser.add_argument(
		"--with-vectors",
		action="store_true",
		help="Include vectors in export. Disabled by default to keep file smaller.",
	)
	return parser.parse_args()


def _point_to_dict(point: Any) -> Dict[str, Any]:
	return {
		"id": point.id,
		"payload": point.payload,
		"vector": point.vector,
	}


def export_collection(
	collection_name: str,
	output_path: str,
	qdrant_url: str,
	qdrant_api_key: Optional[str],
	batch_size: int,
	with_vectors: bool,
) -> int:
	client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

	if not client.collection_exists(collection_name=collection_name):
		raise ValueError(f"Collection not found: {collection_name}")

	all_points: List[Dict[str, Any]] = []
	next_offset = None

	while True:
		points, next_offset = client.scroll(
			collection_name=collection_name,
			limit=batch_size,
			offset=next_offset,
			with_payload=True,
			with_vectors=with_vectors,
		)

		if not points:
			break

		all_points.extend(_point_to_dict(point) for point in points)

		if next_offset is None:
			break

	os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

	exported_at = datetime.now(timezone.utc).isoformat()
	result = {
		"meta": {
			"collection": collection_name,
			"qdrant_url": qdrant_url,
			"with_vectors": with_vectors,
			"batch_size": batch_size,
			"count": len(all_points),
			"exported_at": exported_at,
		},
		"points": all_points,
	}

	with open(output_path, "w", encoding="utf-8") as fp:
		json.dump(result, fp, ensure_ascii=False, indent=2)

	return len(all_points)


def main() -> None:
	load_dotenv()
	args = _parse_args()

	qdrant_url = args.qdrant_url or os.getenv("QDRANT_URL") or "http://localhost:6333"
	qdrant_api_key = args.qdrant_api_key or os.getenv("QDRANT_API_KEY")

	total = export_collection(
		collection_name=args.collection,
		output_path=args.output,
		qdrant_url=qdrant_url,
		qdrant_api_key=qdrant_api_key,
		batch_size=args.batch_size,
		with_vectors=args.with_vectors,
	)

	print(f"[INFO] Exported {total} points from '{args.collection}' to {args.output}")


if __name__ == "__main__":
	main()
