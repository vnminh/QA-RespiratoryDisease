from utils.crawler import WebCrawler
# from utils.nlper import NLPer
from utils.data_generate import DataGenerator
import ssl
import certifi
import json

LIST_DOMAIN_TRAIN = [
    # r'https://www.vinmec.com/vie/benh/hen-suyen-4684',
    # r'https://www.vinmec.com/vie/benh/viem-xoang-2953',
    # r'https://www.vinmec.com/vie/bai-viet/chan-doan-va-dieu-tri-viem-phe-quan-nhung-dieu-can-biet-vi',
    # r'https://www.vinmec.com/vie/bai-viet/cac-benh-ho-hap-thuong-gap-luc-giao-mua-vi',
    # r'https://www.vinmec.com/vie/benh/viem-duong-ho-hap-duoi-2954',
    r'https://www.vinmec.com/vie/benh/viem-duong-ho-hap-tren-2967',
    r'https://www.vinmec.com/vie/bai-viet/cac-benh-viem-duong-ho-hap-thuong-gap-vi',
    # r'https://www.vinmec.com/vie/bai-viet/trieu-chung-va-cach-chua-benh-phoi-tac-nghen-man-tinh-vi',
    # r'https://www.vinmec.com/vie/benh/viem-mui-hong-3290',
    # r'https://vnvc.vn/benh-ve-duong-ho-hap/',
    # r'https://vnvc.vn/benh-ho-hap/',
    # r'https://vnvc.vn/cach-phong-tranh-cac-benh-ve-duong-ho-hap/',
    # r'https://medlatec.vn/tin-tuc/vi-sao-benh-ho-hap-de-mac-phai-khi-giao-mua-va-huong-dan-cach-phong-ngua',
    # r'https://medlatec.vn/tin-tuc/mot-so-benh-ho-hap-thuong-gap-cach-nhan-biet-va-phuong-phap-dieu-tri',
    # r'https://nhathuoclongchau.com.vn/bai-viet/cac-benh-ve-ho-hap-thuong-gap-va-cach-phong-ngua.html',
    # r'https://nhathuoclongchau.com.vn/bai-viet/8-bien-phap-phong-tranh-benh-duong-ho-hap-nen-biet-de-bao-ve-suc-khoe.html',
    # r'https://nhathuoclongchau.com.vn/bai-viet/cach-phan-biet-benh-ly-o-duong-ho-hap-tren-va-duoi.html',
    # r'https://tamanhhospital.vn/tac-nhan-gay-hai-cho-he-ho-hap/',
    # r'https://tytphuongphutrung.medinet.gov.vn/giao-duc-suc-khoe/6-benh-duong-ho-hap-thuong-gap-cmobile8163-54706.aspx',
    # r'https://benhvien74tw.org.vn/viem-duong-ho-hap-tren.html',
    # r'https://bvndgiadinh.org.vn/?p=7965',
    # r'https://benhvienthucuc.vn/song-khoe/benh-ho-hap/6-benh-duong-ho-hap-de-mac-khi-giao-mua',
    # r'https://benhvienphuongdong.vn/benh-ho-hap/',
    # r'https://bvquan5.medinet.gov.vn/chuyen-muc/cac-benh-do-viem-duong-ho-hap-tren-dau-hieu-dieu-tri-va-phong-ngua-cmobile14478-50968.aspx',
    # r'https://bvnguyentriphuong.com.vn/noi-ho-hap/cac-benh-viem-duong-ho-hap',
    # r'https://benhvienhatrung.vn/cac-benh-ho-hap-thuong-gap-luc-giao-mua/',
    # r'https://soyte.caobang.gov.vn/truyen-thong-gdsk/cac-benh-duong-ho-hap-thuong-gap-khi-thoi-tiet-giao-mua-937263',
    # r'https://phenikaamec.com/ch-tai-sao-khi-giao-mua-thoi-tiet-am-chung-ta-thuong-de-mac-benh-viem-duong-ho-hap.html',
    # r'https://www.healthline.com/health/common-respiratory-diseases',
    # r'https://t-matsuoka.com/en/medical-handbook/the-8-most-common-types-of-respiratory-disease',
    # r'https://tamanhhospital.vn/benh-ho-hap-o-tre-em-va-tre-so-sinh/',
]
LIST_DOMAIN_TEST = [
#    r'https://baothachonline.com/cac-benh-ve-duong-ho-hap-va-cach-phong-chong/',
#    r'https://benhvienthucuc.vn/song-khoe/benh-ho-hap/8-benh-ho-hap-thuong-gap-luc-giao-mua',
#    r'https://benhvienthucuc.vn/song-khoe/benh-tre-em/cac-benh-ho-hap-o-tre-em-hay-gap-nhat',
#    r'https://benh.vn/he-ho-hap-va-cac-benh-thuong-gap-2439/',
#    r'https://phongkham5sao.vn/cac-benh-viem-duong-ho-hap-thuong-gap/',
#    r'https://vnexpress.net/nhung-benh-duong-ho-hap-pho-bien-4441299.html',
#    r'https://nhathuoclongchau.com.vn/bai-viet/nhung-benh-duong-ho-hap-thuong-gap-khi-giao-mua.html',
#    r'https://www.pharmacity.vn/benh-ly-ho-hap-thuong-gap-o-tre-em-va-cach-phong-benh.htm',
]
LIST_DOMAIN = [('train',url) for url in LIST_DOMAIN_TRAIN] + [('test',url) for url in LIST_DOMAIN_TEST]
DATA = './Data'
context = ssl.create_default_context(cafile=certifi.where())
context.set_ciphers('DEFAULT@SECLEVEL=1')
crawler = WebCrawler(context=context)
# nlper = NLPer()

data_generator = DataGenerator(
    chunk_size = 4000,
    chunk_overlap = 1000,
    min_chunk_size = 200,
    eval_threshold=0.7,
    llm_weight=0.7,
    bm25_weight=0.3
)

all_crawl_files = []
failed_domains = []

for id, (cata, domain) in enumerate(LIST_DOMAIN, start=40):
    # CRAWL
    file_raw = f'{DATA}/{cata}/raw_{id}.txt'
    # file_processed = f'{DATA}/processed_{id}.txt'
    # image = f'{DATA}/statiscal_{id}.png'
    try:
        with open(file_raw, 'w') as out:
            crawled_data = crawler.crawl(domain)
            out.write(crawled_data)
        all_crawl_files.append((cata,file_raw))
    except Exception as exc:
        failed_domains.append((domain, str(exc)))
        print(f"[WARN] Crawl failed for {domain}: {exc}")
        continue

    # nlper.preprocess(file_raw, file_processed)
    # nlper.plot_statiscal(save_path=image)

    # all_processed_files.append(file_processed)

# Generate Q&A data 
print("\n[INFO] Starting Q&A generation...")
all_qa_data = []
for id, (cata, file_processed) in enumerate(all_crawl_files, start=40):
    print(f"[INFO] Processing: {file_processed}")
    output = f'{DATA}/{cata}/generated_data_{id}.json'
    qa_data = data_generator.generate(
        preprocessed_file_path=file_processed,
        output_path= output
    )
    # with open(output, 'w', encoding='utf-8') as f:
    #     json.dump(qa_data, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] Q&A pairs generated for {file_processed}: {len(qa_data)}")
    print(f"[INFO] Data saved to: {output}")
    all_qa_data.extend(qa_data)

# combined_output = f'{DATA}/generated_data_all.json'
# with open(combined_output, 'w', encoding='utf-8') as f:
#     json.dump(all_qa_data, f, ensure_ascii=False, indent=2)

print(f"\n[INFO] Total Q&A pairs generated: {len(all_qa_data)}")
# print(f"[INFO] Data saved to: {combined_output}")

if failed_domains:
    print(f"\n[WARN] Failed domains: {len(failed_domains)}")
    for domain, err in failed_domains:
        print(f"  - {domain}: {err}")