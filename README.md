# evalkit — MUSt3R / VGGT-Omega değerlendirme altyapısı

Tasarım dokümanındaki mimarinin çalışan hali: **Scene/Prediction → Pipeline (pre → model → post) → kaydet → hizala → metrikler / 3B görüntüleyici.**
Çıkarım (GPU) ile analiz (dizüstü) ayrı komutlardır; arada sadece `results/` klasörü dolaşır.

## 1) 2 dakikada dene (GPU yok, model yok)

```bash
pip install -r requirements.txt
python tools/make_fake_unity.py data/fake_unity          # sahte Unity verisi
python run.py --config configs/smoke_dummy.yaml          # sahte model "çıkarım" yapar
python evaluate.py results/smoke_dummy                   # hizala + metrikler + koşula göre tablo
python view.py results/smoke_dummy --scene plaza_night   # http://localhost:8080 (mavi=tahmin, yeşil=GT)
python -m pytest -q tests                                # birim + düzeltme testleri
python evaluate.py results/a results/b                    # çok koşu: her metrik aynı sahnelerde karşılaştırılır
python evaluate.py results/a --reprocess                  # config'teki post'u (conf. eşiği) ham tahminden yeniden uygula (GPU yok)
python tools/check_unity_export.py data/unity             # gerçek Unity export'unu doğrula
```

**Koşu klasörleri:** Aynı config yeniden çalıştırılırsa kendi klasöründe kaldığı yerden devam eder. Sonucu değiştiren bir ayar
(dataset, pre, model, post) değişirse eski sonucun üstüne yazılmaz: `results/exp01`, `results/exp01_1`, `results/exp01_2` ...
Klasördeki `config.yaml`'ın `run_id`'si de aynı adı alır. Yalnız `post` (ör. confidence eşiği) değiştiyse model yeniden
çalıştırılmaz, önceki klasörlerin ham tahmini kullanılır (o klasörleri silmeyin). Hangi klasöre yazıldığını `run.py` sonunda söyler.
Aynı yola yeni fotoğraf ya da maske koyarsanız fark edilir: `run.py` yeniden üretir, `evaluate.py` eski tahmini yeni veriyle
ölçmez. Başarısız bir `--overwrite` önceki geçerli sonucu silmez.

## 2) Gerçek koşu (Colab / Kaggle / lab GPU'su)

"Lab GPU'su" şart değil: `run.py` herhangi bir CUDA makinede çalışır. Colab hücresi örneği:

```python
!git clone https://github.com/facebookresearch/vggt-omega && cd vggt-omega && pip install -r requirements.txt && pip install -e .
!pip install pyyaml scipy pillow huggingface_hub
from huggingface_hub import login, hf_hub_download
login()                                                   # HF hesabı; checkpoint için erişim onayı GEREKİR
hf_hub_download("facebook/VGGT-Omega", "vggt_omega_1b_512.pt", local_dir="checkpoints")
!python run.py --config configs/exp01_vggt_mask.yaml      # sonuç: results/exp01_vggt_mask/
```
Sonra `results/` klasörünü indirip dizüstünde `python evaluate.py results/exp01_vggt_mask --data-root <veri yolu>`.

**Bellek:** VGGT-Omega README'sine göre A100'de 624x416 girdiyle 100 kare ≈ 13.4 GB tepe bellek (ağırlıklar dahil). 16 GB'lık T4'te
~100 kareye kadar rahat; fazlası için `mode: max_size` (daha küçük girdi) veya `group_frames` + `stitch_groups`.

## 3) Mimari (kısaca)

| Parça | Dosya | Not |
|---|---|---|
| Ortak veri | `evalkit/data/` | `Scene`, `Prediction`, dönüşümler (`conventions.py`). Poz = c2w, 4x4, float64, OpenCV |
| Veri setleri | `evalkit/datasets/` | `unity_synthetic`, `real_scene` (COLMAP sözde-GT) |
| Ön/son adımlar (Strategy) | `evalkit/steps/` | `resize`, `mask_dynamic`, `group_frames` / `confidence_filter`, `stitch_groups` |
| Modeller (Adapter) | `evalkit/models/` | `vggt_omega`, `must3r` (dış komut köprüsü + `tools/must3r_export.py`), `dummy`. Maske/dolgu/kırpma hizası modelden bağımsız: `pixelmap.py` |
| Pipeline (Template Method) | `evalkit/pipeline.py` | süre + GPU tepe belleği burada ölçülür |
| Hizalama | `evalkit/align.py` | Sim(3): kamera merkezleri **ve dönmeleri** birlikte (Procrustes), isteğe bağlı RANSAC; ölçek belirsizse uyarır, ölçek hiçbir zaman negatif olmaz. Nokta bulutu, derinlik, RPE, stitch ve viewer bunu kullanır; ATE yalnız merkezlerle kendi hizalamasını yapar |
| Metrikler | `evalkit/metrics/` | `rra_rta`, `pose_auc`, `ate`, `rpe`, `chamfer` (+precision/recall/F-score), `depth` (AbsRel, δ<1.25; statik/dinamik), `dynamic`, `cost`. GT yoksa gereksinimi olanlar atlanır |
| Registry | `evalkit/registry.py` | config'teki isim → nesne |

Yeni bileşen = tek dosya + dekoratör:
```python
@register("pre_step", "benim_adimim")
class BenimAdimim(PreStep):
    def apply(self, scene): ...
```
(Dosyayı ilgili paketin `__init__.py`'sine import etmeyi unutma.) Sonra config'te `- {name: benim_adimim}`.

**Yeni model eklerken** maske veya dolgu için modele özel kod yazmayın. Modelin kendi görüntü yükleyicisini
`pixelmap.probe_loader`'a verin: siyah, beyaz ve maske görüntülerini o yükleyiciden geçirip dolguyu, kişilerin yerini ve
kırpmayı çıktıdan okur. Her nokta için `point_src` (geldiği piksel) de verin; gökyüzü böyle ayıklanır. Örnek: `vggt_omega_adapter.py`. Ayrı ortamda çalışan model için `must3r_adapter.py`'deki `.npz` sözleşmesi.

## 4) Tanımlar / kararlar

- **RRA/RTA**: tüm kare çiftleri için göreli dönme hatası / göreli öteleme *yönü* hatası. `RTA` işaretten bağımsızdır (0–90°, VGGT geleneği); `RTA_signed` ters yönü de yakalar (0–180°). GT hareketi (en büyük GT çift hareketinin %0.1'inden) küçük olan çiftlerde yön tanımsızdır: RTA'dan çıkarılır (hiç çift kalmazsa NaN, ortalamada atlanır) ve AUC'de yalnız dönme hatası kullanılır. `valid_pair_frac` raporlanır. Hizalamadan bağımsız. 20 000 çiftten fazlası rastgele örneklenir.
- **AUC@30**: çift başına max(dönme, öteleme) hatasının 0–30° birikimli doğruluk eğrisi altındaki alan.
- **ATE**: kamera konumu hatası (RMSE). Standart tanım: hizalama yalnız kamera merkezlerinden (Umeyama) bulunur; yönelim hatası karışmaz (onu RRA/AUC ölçer), fotoğraf sırasından bağımsızdır (+ `ATE_norm`: GT yörünge yarıçapına oranı; farklı ölçekli sahneleri kıyaslamak için).
- **Chamfer**: (accuracy + completeness)/2. KD-ağaçları tam bulutlarla kurulur, yalnız sorgular seyreltilir (kusursuz tahmin = 0). Accuracy tahmindeki dinamik nesne noktalarını cezalandırır. **Gökyüzü** hesaba katılmaz: GT'de yüzey olmayan piksellerden gelen noktalar ayıklanır (`ignore_sky`, oranı `Sky_point_frac`). Karar yalnız GT'den verilir, her model için aynıdır. GT derinlik varsa kesin, yoksa `points.npy`'den yaklaşıktır. Completeness varsayılan olarak yalnız **GT kameralarının gördüğü** GT noktaları üzerinden hesaplanır (`visible_only`; kapanma denetlenmez). `Precision/Recall/F@τ` eşikleri sahne birimindedir (`fscore_thresholds`).
- **RPE**: ardışık (`delta`) kareler arası göreli poz hatası, hizalama sonrası; kareler zamansal sıradaysa anlamlıdır.
- **Derinlik** (`depth`): AbsRel ve δ<1.25, GT derinlik `frames[].depth` (.npy, metre) ile; dinamik maske varsa `_static/_dynamic` ayrı raporlanır. GT derinlik, modelin yükleyicisiyle aynı kırpma/dolgudan geçirilir. Maskeli koşuda maskelenen pikseller sayılmaz: maskeli ile maskesizi `AbsRel_static` üzerinden karşılaştırın. **Dinamik** (`dynamic`): tahmin noktalarının dinamik pikselden gelen oranı ve statik GT'ye uzaklıkları. Dinamik nesnelerin *kendi* 3B GT'si olmadığından nokta bulutu kalitesi onlar için ölçülemez; yalnız derinlik üzerinden ölçülür.
- **Hizalama**: merkezler + dönmeler (`Aligner(rot_weight=...)`). Merkezler hareketsizse ölçek belirsizdir: s=1 alınır, uyarı verilir (`scale_ambiguous`) ve metre cinsinden metrikler (ATE, RPE, Chamfer, derinlik) o sahnede atlanır. Kamera konumları yönelimlerle çelişiyorsa (model kameraları ters tarafa koymuşsa) yalnız merkezlerle hizalanır ve uyarılır. `sim3_scale` raporda `diagnostics` altındadır, ortalamaya girmez.
- **Başarısızlık ve ceza**: Model bir sahnede çökerse ya da kullanılamaz çıktı verirse (ör. boş nokta bulutu), 0-1 arası metrikler (RRA, RTA, AUC, precision/recall/F, δ<1.25) o sahnede **0** sayılır ve ortalamaya girer (tabloda `!`). ATE, Chamfer ve AbsRel'e ceza yazılmaz. Bellek yetmemesi, kurulum/ayar hatası, post hatası, okunamayan ya da değişmiş veri (ör. bozuk fotoğraf) ve henüz çalıştırılmamış sahne ayrı etiketlenir, ceza almaz (bellek, modelin hatası değil donanımın sınırıdır). GT'si olmayan ya da modelin hiç üretmediği metrik atlanır. Ortalaması tüm sahneleri kapsamayan her metrik raporda yazılır.
- **Karşılaştırma** (`evaluate.py a b`): her metrik, tüm koşularda değeri olan aynı sahnelerin ortalamasıdır; kaç sahne kullanıldığı tabloda yazar. Aynı `run_id`'li koşular klasör adıyla ayrılır. `--scenes` ile kısmi değerlendirme `metrics_partial.json`'a yazılır.
- **Eski tahmin**: her tahmine çıkarımı etkileyen config'in (dataset/pre/model) ve post'un hash'i yazılır; eşleşmeyen tahmin için uyarı verilir. Config'ten çıkarılmış ama diskte kalmış sahneler ortalamaya girmez.
- **Ham tahmin**: `prediction_raw.npz` (post uygulanmamış) saklanır; post adımı hata verse bile silinmez; `evaluate.py --reprocess` config'teki güncel post ayarlarıyla `prediction.npz`'yi GPU olmadan yeniler.
- **confidence_filter**: varsayılan `mode: percentile` (0.3 = en düşük %30 güveni at). Güven ölçekleri modele göre farklı olduğu için mutlak eşik yerine bu.
- **Süre**: `inference_s` yalnız model ileri geçişidir (adaptör `model_s` bildiriyorsa; VGGT-Omega adaptörü bildirir). PNG yazma/okuma ve derinlik→nokta dönüşümü `preprocess_s`/`postprocess_s`, toplam `total_s` olarak ayrı tutulur. Ağırlık yükleme hariç. MUSt3R kendi süresini ve GPU belleğini export betiğinden bildirir.

## 5) ⚠️ Doğrulanması gerekenler (ben göremediğim / emin olamadığım yerler)

1. **Unity export formatı** — `evalkit/datasets/unity.py` başındaki düzeni (transforms.json + images/ + masks/ + depth/ + points.npy) **varsaydım**; `data/unity` bu depoda yok (yalnız `fake_unity`). Gerçek export gelince `python tools/check_unity_export.py data/unity` çalıştırın: ham matrisi, her kamerayı ayrı ayrı ve bilinen noktaları denetler. Küçük hataları (birkaç derece, yarım metre) yalnız `check_points` yakalar; Unity tarafında şöyle yazılır (Unity'de **denenmedi**):
   ```csharp
   var m = cam.transform.localToWorldMatrix;            // cameraToWorldMatrix DEĞİL
   for (int r = 0; r < 4; r++)
       for (int c = 0; c < 4; c++)
           c2w.Add(m[r, c]);                            // m[i] DEĞİL: o sütun sırasıdır
   // kare başına ~5 bilinen nokta (görünen, sabit nesne köşeleri):
   Vector3 p = cam.WorldToScreenPoint(worldPoint);      // yalnız p.z > 0 ise kullanın
   // sayıları yazarken (Türkçe Windows 1.5'i "1,5" yazar):  x.ToString(CultureInfo.InvariantCulture)
   // "check_points": [{"world": [x, y, z], "pixel": [p.x, cam.pixelHeight - p.y]}, ...]
   ```
   **Derinlik:** metre cinsinden, kameranın baktığı yönde (z) ölçülmüş, ilk satır görüntünün ÜSTÜ, **gökyüzü = 0**. Denetleyici baş aşağı derinliği/maskeyi, ışın boyunca ölçülmüş uzaklığı, yanlış birimi ve gökyüzüne yazılmış uzak düzlemi yakalar; bunun için `points.npy` yüzeyleri sık örneklemelidir. Uzak düzlem 1000 m değilse `transforms.json`'a `"far"` ekleyin.
2. **VGGT-Omega** — Extrinsics'in world-to-camera olduğu repo kaynağından doğrulandı (`extrinsics_are_w2c: true`). Adaptör, gerçek ağ rastgele ağırlıklarla çalıştırılarak denendi: tensör şekilleri doğru. **Gerçek checkpoint ile GPU'da henüz çalıştırılmadı:** ilk koşuyu tek ve küçük bir sahneyle yapın (`run.py ... --scenes plaza_day`).
3. **MUSt3R** — `tools/must3r_export.py` yazıldı ve MUSt3R'nin gerçek koduyla, küçük rastgele ağırlıklarla uçtan uca denendi. **Gerçek ağırlıklarla, GPU'da ve `--retrieval` ile henüz çalıştırılmadı;** exp03 varsayılan olarak retrieval kullanır. Kapatmak için exp03'teki `command` satırından `--retrieval {retrieval}` kısmını silin. Retrieval için MUSt3R ortamında `asmk` ve `faiss`, ağırlığın yanında da `..._codebook.pkl` gerekir. MUSt3R fotoğrafları farklı sırada döndürür; pozlar dosya adıyla eşlenir.
4. **Checkpoint seçimi** — bkz. bölüm 6. VGGT-Omega'nın kendi değerlendirme betiği `mode: max_size`, `image_resolution: 512` kullanır (config'lerdeki ayar); reproduction.md ise 416 checkpoint'i için `image_resolution: 416` önerir. Hangisini kullandığınızı raporda yazın.
5. `group_frames` pencereleri **dosya sırasına** göre keser; gerçekten sırasız koleksiyonlarda retrieval tabanlı gruplama gerekir (şimdilik yok).
6. **COLMAP sözde-GT** yalnız TXT biçiminde okunur (`.bin` ise uyarı ve çevirme komutu verilir). Hareketli nesnelerden etkilenebilir (poz/ölçek hatası olabilir). Gerçek sahnelerde `masks/<görüntü>.png` varsa dinamik maske olarak yüklenir; yine de COLMAP'i maskeli çalıştırmak (özellik çıkarımında maske) önerilir. Gerçek sahnelerde Chamfer GT'si yoktur.
7. **EXIF**: yan ya da ters kaydedilmiş telefon fotoğrafları COLMAP yoksa maskesiyle birlikte dik çevrilir. 180° ve kare fotoğrafta maskenin dosyadaki (çevrilmemiş) görüntüye göre çizildiği varsayılır. COLMAP pozları yan haline göre olduğundan COLMAP varken çevrilmez ve uyarılır: fotoğrafları çevirip COLMAP'i yeniden çalıştırın.

## 6) Dikkat edilecekler (bilerek değiştirilmeyenler)

- **Checkpoint:** Kendi Unity verimizde `vggt_omega_1b_512.pt` kullanılabilir. TUM, Bonn, IMC Phototourism gibi açık veri setlerinde `vggt_omega_1b_416_reproduce.pt` kullanın, çünkü 512'nin eğitim verisi bu tür test setleriyle çakışıyor olabilir. Raporda hangisini kullandığınızı yazın.
- **Kalabalık oranı:** `meta.json` içine planlanan seviyeyi metin olarak yazın: `"crowd": "25%"`. Ölçülen kesin değeri ayrı bir ondalık alanda tutun; ondalık değerler koşul tablosuna girmez.
- **RPE:** Komşu dosyaları karşılaştırır, sırasız fotoğraflarda anlamsızdır. Yalnız sıralı karelerde kullanın. exp01, exp02 ve exp03 config'lerinde hâlâ açık: fotoğraflarınız sırasızsa `metrics` satırından `rpe`'yi silin.
- **ATE, Chamfer, AbsRel:** Başarısız sahneye ceza verilmez. Bu değerleri başarısız sahne sayısıyla birlikte okuyun.
- **Fotoğraf boyutu:** Unity'den tüm kareleri aynı boyutta alın. Farklı boyutlarda VGGT-Omega beyaz kenar ekler; bunun pozlara etkisi ölçülmedi.
- **Kaggle:** Checkpoint'i `/kaggle/working` dışında tutun. Yer azalırsa `prediction_raw.npz` yerine `prediction.npz` dosyasını silin (`evaluate.py ... --reprocess` onu GPU olmadan yeniden üretir).
