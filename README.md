# evalkit — MUSt3R & VGGT-Omega Değerlendirme Altyapısı

Kamera pozu kestirimi ve 3B yeniden yapılandırma modellerini (**VGGT-Omega**, **MUSt3R**) sentetik (Unity) ve gerçek (COLMAP) sahnelerde tek bir standart altında çalıştırmak, hizalamak, değerlendirmek ve 3B görüntülemek için modüler değerlendirme paketi.

**Akış:** `Scene → Pipeline (pre → model → post) → diske kaydet → Sim(3) hizalama → metrikler / 3B görüntüleyici`  
Çıkarım (GPU) ve analiz (dizüstü) birbirinden ayrılmıştır; iki aşama arasında yalnızca `results/` klasörü taşınır.

---

## 1. Hızlı Başlangıç (GPU ve Model Olmadan)

```bash
pip install -r requirements.txt

python tools/make_fake_unity.py data/fake_unity          # sahte Unity verisi üretir
python run.py --config configs/smoke_dummy.yaml          # sahte model ile çıkarım yapar
python evaluate.py results/smoke_dummy                   # hizalama + metrikler + koşul tablosu
python view.py results/smoke_dummy --scene plaza_night   # http://localhost:8080 (mavi=tahmin, yeşil=GT)
python -m pytest -q tests                                # birim ve regresyon testleri
```

### Sık Kullanılan Komutlar

```bash
python evaluate.py results/a results/b                    # birden çok koşuyu ortak sahnelerde karşılaştır
python evaluate.py results/a --reprocess                  # config'teki post adımlarını ham tahminden yeniden uygula (GPU gerekmez)
python tools/check_unity_export.py data/unity             # Unity export formatını doğrula
```

---

## 2. Gerçek GPU Koşusu (Colab / Kaggle / Lab)

### VGGT-Omega Örneği (Colab)

```python
!git clone https://github.com/facebookresearch/vggt-omega && cd vggt-omega && pip install -r requirements.txt && pip install -e .
!pip install pyyaml scipy pillow huggingface_hub

from huggingface_hub import login, hf_hub_download
login()                                                   # HuggingFace erişim onayı gerekir
hf_hub_download("facebook/VGGT-Omega", "vggt_omega_1b_512.pt", local_dir="checkpoints")

!python run.py --config configs/exp01_vggt_mask.yaml      # çıktı: results/exp01_vggt_mask/
```

Sonrasında `results/` klasörünü indirip yerel makinede çalıştırın:

```bash
python evaluate.py results/exp01_vggt_mask --data-root <veri_yolu>
```

> **Bellek notu:** VGGT-Omega A100 üzerinde `624x416` girdiyle 100 karede ~13.4 GB tepe bellek kullanır. 16 GB T4 üzerinde ~100 kareye kadar rahattır; daha uzun sekanslar için `mode: max_size` veya `group_frames` + `stitch_groups` kullanın.

### Koşu Klasörleri ve Önbellekleme

- Aynı config ile yeniden çalıştırıldığında yarıda kalan sahnelerden devam edilir.
- Sonucu etkileyen bir ayar (`dataset`, `pre`, `model`, `post`) değişirse eski sonuçların üzerine yazılmaz; `results/exp01`, `results/exp01_1`, `results/exp01_2` ... şeklinde yeni klasör açılır (`config.yaml` içindeki `run_id` de buna göre güncellenir).
- Yalnızca `post` ayarları (ör. `confidence_filter` eşiği) değiştiyse model tekrar çalıştırılmaz; önceki klasördeki `prediction_raw.npz` kullanılır (bu klasörleri silmeyin).
- Aynı klasör yolundaki fotoğraf veya maske dosyaları değişirse `data_id` parmak iziyle fark edilir; `run.py` yeniden çıkarım yapar, `evaluate.py` eski tahmini yeni veriyle ölçmez.
- Başarısız bir `--overwrite` denemesi önceki geçerli sonucu silmez.

---

## 3. Mimari

| Modül | Konum | Açıklama |
|---|---|---|
| Ortak veri | `evalkit/data/` | `Scene`, `Prediction`, koordinat dönüşümleri (`conventions.py`). Poz: `c2w`, `4x4`, `float64`, OpenCV |
| Veri setleri | `evalkit/datasets/` | `unity_synthetic`, `real_scene` (COLMAP sözde-GT) |
| Ön / son adımlar | `evalkit/steps/` | `resize`, `mask_dynamic`, `group_frames` / `confidence_filter`, `stitch_groups` |
| Model adaptörleri | `evalkit/models/` | `vggt_omega`, `must3r` (`tools/must3r_export.py` köprüsü), `dummy`, ortak hizalama sondası `pixelmap.py` |
| Pipeline | `evalkit/pipeline.py` | Ön işleme → model → son işleme akışı; süre ve GPU tepe belleği ölçümü |
| Hizalama | `evalkit/align.py` | Merkez + dönme tabanlı Sim(3) (Procrustes), isteğe bağlı RANSAC (`ATE` kendi merkez-tabanlı hizalamasını yapar) |
| Metrikler | `evalkit/metrics/` | `rra_rta`, `pose_auc`, `ate`, `rpe`, `chamfer`, `depth`, `dynamic`, `cost` |
| Kayıt sistemi | `evalkit/registry.py` | Config isimlerinden bileşen oluşturma |

### Yeni Bileşen / Model Ekleme

- **Yeni adım veya metrik:** Uygun pakete sınıfı ekleyip `@register(...)` dekoratörüyle kaydedin ve paketin `__init__.py` dosyasında import edin.
- **Yeni model:** Görüntü kırpma/dolgu/maske kurallarını modele özel yeniden yazmayın; modelin görüntü yükleyicisini `pixelmap.probe_loader`'a verin. Gökyüzü filtrelemesi için nokta başına `point_src` bilgisini doldurun (örnek: `evalkit/models/vggt_omega_adapter.py`). Ayrı ortam gerektiren modeller için `evalkit/models/must3r_adapter.py` `.npz` sözleşmesini kullanın.

---

## 4. Metrikler ve Değerlendirme Kuralları

- **RRA / RTA:** Tüm kare çiftleri için göreli dönme ve öteleme *yönü* hatası (hizalamadan bağımsız, >20 000 çiftte rastgele örneklenir). `RTA` işaretsizdir (0–90°, VGGT geleneği); `RTA_signed` ters yönü de yakalar (0–180°). GT hareketi çok küçük olan çiftler (`< 0.001 × yörünge boyutu`) RTA'dan çıkarılır (`valid_pair_frac` raporlanır); AUC'de bu çiftler için yalnızca dönme hatası kullanılır.
- **AUC@30:** Çift başına `max(dönme, öteleme)` hatasının 0–30° birikimli doğruluk eğrisi altındaki alan.
- **ATE:** Mutlak kamera konumu RMSE'si (+ `ATE_norm`). Standart tanım gereği yalnız kamera merkezleriyle Umeyama Sim(3) hizalaması yapar; yönelim hatasından ve fotoğraf sırasından bağımsızdır.
- **RPE:** Ardışık (`delta`) kareler arası göreli poz hatası. Yalnızca zamansal sıralı karelerde anlamlıdır; sırasız koleksiyonlarda config'teki `metrics` listesinden `rpe`'yi kaldırın.
- **Chamfer & Precision / Recall / F-score:** KD-ağaçları tam bulutlarla kurulur, yalnızca sorgular seyreltilir (kusursuz tahmin = `0`). `ignore_sky=True` ile GT'de yüzeye denk gelmeyen (gökyüzü) piksellerden gelen noktalar dışarıda bırakılır (`Sky_point_frac`). Completeness varsayılan olarak yalnızca GT kameralarının gördüğü GT noktaları üzerinden ölçülür (`visible_only=True`, kapanma denetlenmez).
- **Derinlik (`depth`) & Dinamik (`dynamic`):** `AbsRel` ve `δ < 1.25`, varsa dinamik maskeye göre `_static` / `_dynamic` ayrı raporlanır. GT derinlik, model yükleyicisinin kırpma/dolgu düzenine taşınır. Maskeli ve maskesiz koşuları `AbsRel_static` üzerinden karşılaştırın.
- **Hizalama ve sabit kameralar:** `Aligner`, merkez ve dönmeleri birlikte çözer; konumlar yönelimlerle çelişirse (ör. ters yerleşim) ölçek negatif yapılmaz, yalnız merkezlerle hizalanıp uyarı verilir. Kamera merkezleri hareketsizse ölçek belirsiz sayılır (`scale_ambiguous`) ve metre cinsinden metrikler o sahnede atlanır. `sim3_scale` ortalamaya girmez, `diagnostics` altında tutulur.
- **Başarısızlık ve karşılaştırma:** Model çökerse 0–1 arası metrikler `0` sayılır (tabloda `!`); `ATE`, `Chamfer` ve `AbsRel`'e ceza yazılmaz. OOM, kurulum, post veya bozuk veri hataları ayrı etiketlenir ve cezalandırılmaz. `evaluate.py a b` her metriği tüm koşularda değeri bulunan aynı sahneler üzerinde karşılaştırır.
- **Süre (`cost`):** `inference_s` yalnızca model ileri geçişidir (`model_s` bildiriliyorsa); G/Ç ve nokta üretimi `preprocess_s` / `postprocess_s` olarak ayrı tutulur.

---

## 5. Veri Formatları

### Unity Sentetik Export (`unity_synthetic`)

Beklenen klasör düzeni (`evalkit/datasets/unity.py`):
- `transforms.json`, `images/000000.png ...`, `masks/000000.png ...` (opsiyonel), `depth/000000.npy ...` (opsiyonel, metre, z-derinlik, ilk satır ÜST, gökyüzü = `0`), `points.npy` (opsiyonel), `meta.json` (opsiyonel).
- `meta.json` içinde koşul gruplaması için planlanan seviyeyi metin olarak yazın (ör. `"crowd": "25%"`); ondalık sayılar koşul tablosuna girmez.

Unity tarafında matris ve bilinen nokta export şablonu (gerçek Unity export'u sonrası `python tools/check_unity_export.py data/unity` ile doğrulayın):

```csharp
var m = cam.transform.localToWorldMatrix;            // cameraToWorldMatrix DEĞİL
for (int r = 0; r < 4; r++)
    for (int c = 0; c < 4; c++)
        c2w.Add(m[r, c]);                            // m[i] sütun sırasıdır, kullanmayın

// Kare başına ~5 sabit nokta (yalnız p.z > 0 olanlar):
Vector3 p = cam.WorldToScreenPoint(worldPoint);
// Ondalık ayracı için InvariantCulture kullanın: x.ToString(CultureInfo.InvariantCulture)
// "check_points": [{"world": [x, y, z], "pixel": [p.x, cam.pixelHeight - p.y]}]
```

### Gerçek Sahneler (`real_scene`) ve EXIF

- COLMAP çıktısı yalnızca `TXT` formatında (`sparse/0/{cameras,images}.txt`) okunur; `.bin` varsa uyarı ve dönüştürme komutu gösterilir. Dinamik nesneler için COLMAP'in maskeli çalıştırılması önerilir.
- COLMAP yoksa EXIF yönüne göre yan/ters fotoğraflar ve maskeleri dik çevrilir; COLMAP varsa pozlar ham dosyaya göre olduğu için çevrilmez ve uyarı verilir.

---

## 6. Model Notları ve Önemli Uyarılar

- **VGGT-Omega checkpoint:** Kendi Unity verinizde `vggt_omega_1b_512.pt` (`image_resolution: 512`, `mode: max_size`); TUM / Bonn / IMC Phototourism gibi açık veri setlerinde eğitim çakışmasını önlemek için `vggt_omega_1b_416_reproduce.pt` (`image_resolution: 416`) kullanın. `extrinsics_are_w2c: true` repo kaynağından doğrulanmıştır; gerçek GPU ağırlıklarıyla ilk denemeyi tek bir küçük sahnede (`--scenes plaza_day`) yapın.
- **MUSt3R (`exp03`):** `tools/must3r_export.py` varsayılan olarak `--retrieval` kullanır (MUSt3R ortamında `asmk`, `faiss` ve ağırlığın yanında `..._codebook.pkl` gerektirir). Retrieval olmadan çalıştırmak için `configs/exp03_must3r.yaml` içindeki `command` satırından `--retrieval {retrieval}` kısmını silin.
- **Fotoğraf boyutu:** Unity'den tüm kareleri aynı boyutta alın (farklı boyutlarda VGGT-Omega beyaz dolgu ekler).
- **Kaggle depolama:** Checkpoint dosyalarını `/kaggle/working` dışında tutun. Disk dolarsa `prediction_raw.npz` yerine `prediction.npz` dosyalarını silin (`evaluate.py --reprocess` ile yeniden üretilebilir).
