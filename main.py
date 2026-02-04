from crawler import WebCrawler
from nlper import NLPer
# from data_generate import DataGenerator
import ssl

LIST_DOMAIN = [
    r'https://moh.gov.vn/tin-lien-quan/-/asset_publisher/vjYyM7O9aWnX/content/6-benh-uong-ho-hap-thuong-gap-khi-thoi-tiet-chuyen-lanh',
    r'https://vnvc.vn/benh-ve-duong-ho-hap/',
]
DATA = './Data'
context = ssl.SSLContext(ssl.PROTOCOL_TLSv1_2)
context.set_ciphers('DEFAULT@SECLEVEL=1')
crawler = WebCrawler(context=context)
nlper = NLPer()

# Initialize DataGenerator
# Set your OpenAI API key in environment variable OPENAI_API_KEY
# or pass it directly: DataGenerator(api_key="your-key")
# data_generator = DataGenerator(
#     chunk_size=1000,
#     eval_threshold=0.6,
#     llm_weight=0.7,
#     bm25_weight=0.3
# )

# all_processed_files = []

for id, domain in enumerate(LIST_DOMAIN):
    # CRAWL

    file_raw = f'{DATA}/raw_{id}.txt'
    file_processed = f'{DATA}/processed_{id}.txt'
    image = f'{DATA}/statiscal_{id}.png'
    with open(file_raw, 'w') as out:
        crawled_data = crawler.crawl(domain)
        out.write(crawled_data)

    nlper.preprocess(file_raw, file_processed)
    nlper.plot_statiscal(save_path=image)

    # all_processed_files.append(file_processed)

# # Generate Q&A data from all processed files
# print("\n[INFO] Starting Q&A generation...")
# all_qa_data = []
# for file_processed in all_processed_files:
#     print(f"[INFO] Processing: {file_processed}")
#     qa_data = data_generator.generate(
#         preprocessed_file_path=file_processed,
#         output_path=f'{DATA}/generated_data.json'
#     )
#     all_qa_data.extend(qa_data)

# # Save combined results
# import json
# combined_output = f'{DATA}/generated_data.json'
# with open(combined_output, 'w', encoding='utf-8') as f:
#     json.dump(all_qa_data, f, ensure_ascii=False, indent=2)

# print(f"\n[INFO] Total Q&A pairs generated: {len(all_qa_data)}")
# print(f"[INFO] Data saved to: {combined_output}")