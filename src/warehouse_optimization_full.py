"""
=============================================================
 SİPARİŞ TOPLAMA ROTA OPTİMİZASYONU
 Miuul AI Data Scientist Bootcamp — Bitirme Projesi

 YAZAR   : Necati
 VERİ    : PMC12269467 — Ayakkabı Fabrikası Deposu
 KAYNAK  : abc.erciyes.edu.tr | D. Karaboga (2005)
=============================================================

PROJE MİMARİSİ:
  Faz 1  → EDA & Veri Ön İşleme
  Faz 2  → Feature Engineering & Wave Mesafesi
  Faz 3  → ABC Analizi (Stok Sınıflandırma & Yerleşim)
  Faz 4  → Apriori Birliktelik Kuralları
  Faz 5  → Apriori + ABC Birleşik Optimizasyon (ÖZGİN)
  Faz 6  → Hiperparametre Optimizasyonu (Grid Search)
  Faz 7  → ML Modeli (Linear Regression + Random Forest)
  Faz 8  → Storage Policy Karşılaştırması

ÇALIŞTIRMA:
  uv run src/warehouse_optimization_full.py
=============================================================
"""

# ── IMPORTS ──────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import ast, os, random, time, warnings, json, itertools
from collections import defaultdict
from scipy.stats import skew

from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)
os.makedirs('outputs', exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

print("=" * 65)
print("  SİPARİŞ TOPLAMA ROTA OPTİMİZASYONU")
print("  Miuul AI Data Scientist Bootcamp — Bitirme Projesi")
print("=" * 65)


# ════════════════════════════════════════════════════════════════
# ORTAK YARDIMCI FONKSİYONLAR
# ════════════════════════════════════════════════════════════════

def remove_dups(lst):
    return list(dict.fromkeys(lst))

def calc_dist_lc(lc_list, lc_coords):
    """LC listesi üzerinden Öklid toplam mesafe."""
    t = 0
    for i in range(len(lc_list) - 1):
        p1, p2 = lc_coords[lc_list[i]], lc_coords[lc_list[i+1]]
        t += np.sqrt((p1['x_nav']-p2['x_nav'])**2 + (p1['y_nav']-p2['y_nav'])**2)
    return t

def greedy_lc_route(lc_list, lc_coords):
    """En Yakın Komşu sezgiseli — LC bazlı."""
    lc_list = remove_dups(lc_list)
    if len(lc_list) <= 1: return lc_list
    route = [lc_list[0]]; rem = lc_list[1:]
    while rem:
        cur = route[-1]
        nearest = min(rem, key=lambda l: np.sqrt(
            (lc_coords[cur]['x_nav']-lc_coords[l]['x_nav'])**2 +
            (lc_coords[cur]['y_nav']-lc_coords[l]['y_nav'])**2))
        route.append(nearest); rem.remove(nearest)
    return route

def two_opt(route):
    r = route[:]
    i, j = sorted(random.sample(range(len(r)), 2))
    r[i:j+1] = reversed(r[i:j+1])
    return r

def abc_optimize_lc(lc_list, lc_coords, colony_size=20,
                    max_cycles=150, limit_mult=1.0, guided_seed=None):
    """
    Yapay Arı Kolonisi Algoritması — LC permütasyon versiyonu.
    Kaynak: Karaboga (2005), abc.erciyes.edu.tr
    guided_seed: Apriori cluster sıralamasından gelen başlangıç rotası.
    """
    lc_list = remove_dups(lc_list)
    n = len(lc_list)
    if n <= 2:
        return calc_dist_lc(lc_list, lc_coords), lc_list, []

    food_n = colony_size // 2
    limit  = max(1, int(food_n * n * limit_mult))

    def fit(r):
        d = calc_dist_lc(r, lc_coords)
        return 1.0 / d if d > 0 else 0

    foods = []
    for i in range(food_n):
        if i == 0 and guided_seed:
            g   = [x for x in guided_seed if x in lc_list]
            rem = [x for x in lc_list if x not in g]
            r   = g + rem
        else:
            r = lc_list[:]
            random.shuffle(r)
        foods.append(r)

    fits   = [fit(r) for r in foods]
    trial  = [0] * food_n
    best_r = foods[int(np.argmax(fits))][:]
    best_d = calc_dist_lc(best_r, lc_coords)
    history = [best_d]

    for _ in range(max_cycles):
        # Employed bees
        for i in range(food_n):
            if len(foods[i]) < 2: continue
            nr = two_opt(foods[i]); nf = fit(nr)
            if nf > fits[i]: foods[i]=nr; fits[i]=nf; trial[i]=0
            else: trial[i] += 1

        # Onlooker bees
        total = sum(fits)
        probs = [f/total for f in fits] if total > 0 else [1/food_n]*food_n
        for _ in range(food_n):
            i = random.choices(range(food_n), weights=probs, k=1)[0]
            if len(foods[i]) < 2: continue
            nr = two_opt(foods[i]); nf = fit(nr)
            if nf > fits[i]: foods[i]=nr; fits[i]=nf; trial[i]=0
            else: trial[i] += 1

        # Memorize best
        bi = int(np.argmax(fits))
        if fits[bi] > (1.0/best_d if best_d > 0 else 0):
            best_r = foods[bi][:]; best_d = calc_dist_lc(best_r, lc_coords)

        # Scout bees
        for i in range(food_n):
            if trial[i] > limit:
                r = lc_list[:]; random.shuffle(r)
                foods[i]=r; fits[i]=fit(r); trial[i]=0

        history.append(best_d)

    return best_d, best_r, history

def outlier_thresholds(df, col, q1=0.25, q3=0.75):
    Q1, Q3 = df[col].quantile(q1), df[col].quantile(q3)
    IQR = Q3 - Q1
    return Q1 - 1.5*IQR, Q3 + 1.5*IQR

def replace_outlier(df, col):
    low, up = outlier_thresholds(df, col)
    df.loc[df[col] > up, col] = up
    df.loc[df[col] < low, col] = low

def grab_col_names(df, cat_th=10, car_th=20):
    cat_cols    = [c for c in df.columns if str(df[c].dtype) in ['object','category','bool']]
    num_but_cat = [c for c in df.columns if df[c].nunique() < cat_th
                   and df[c].dtype in ['int64','float64']]
    cat_but_car = [c for c in df.columns if df[c].nunique() > car_th
                   and str(df[c].dtype) in ['object','category']]
    cat_cols = [c for c in cat_cols + num_but_cat if c not in cat_but_car]
    num_cols = [c for c in df.columns if df[c].dtype in ['int64','float64']
                and c not in cat_cols]
    print(f"  Observations: {df.shape[0]:,} | Variables: {df.shape[1]}")
    print(f"  Cat: {len(cat_cols)} | Num: {len(num_cols)} | Cat_but_Car: {len(cat_but_car)}")
    return cat_cols, num_cols, cat_but_car


# ════════════════════════════════════════════════════════════════
# FAZ 1 — VERİ YÜKLEME & EDA
# ════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("  FAZ 1: EDA & VERİ ÖN İŞLEME")
print("─"*65)

df_orders  = pd.read_csv('data/Customer_Order.csv', sep=';')
df_product = pd.read_csv('data/Product.csv', sep=';')
df_waves   = pd.read_csv('data/Picking_Wave.csv', sep=';')
df_storage = pd.read_csv('data/Storage_Location.csv', sep=',')
df_nav     = pd.read_csv('data/Support_Points_Navigation.csv', sep=';')
df_class_s = pd.read_csv('data/Class_Based_Storage.csv', sep=';')
df_ded_s   = pd.read_csv('data/Dedicated_Storage.csv', sep=';')
df_hyb_s   = pd.read_csv('data/Hybrid_Storage.csv', sep=';')
df_rnd_s   = pd.read_csv('data/Random_Storage.csv', sep=',')

df_nav[['x_nav','y_nav','z_nav']] = df_nav['points_specified'].apply(
    lambda v: pd.Series(ast.literal_eval(v)))

print("[✓] Tüm veri setleri yüklendi.")
for name, df in [('Customer_Order',df_orders),('Product',df_product),
                 ('Picking_Wave',df_waves),('Storage_Location',df_storage),
                 ('Navigation',df_nav)]:
    print(f"  {name:<22}: {df.shape[0]:>7,} satır × {df.shape[1]} sütun")

# ── Temizlik & Tip Dönüşümleri ────────────────────────────────
df_orders['Reference']   = df_orders['Reference'].str.strip()
df_product['Reference']  = df_product['Reference'].str.strip()
df_product['ABCCOD']     = df_product['ABCCOD'].str.strip()
df_waves['locations']    = df_waves['locations'].str.strip()
df_waves['reference']    = df_waves['reference'].str.strip()
df_storage['originalLocation'] = df_storage['originalLocation'].str.strip()
df_storage[['x','y','z']] = df_storage[['x','y','z']].apply(pd.to_numeric, errors='coerce')
df_orders['creationDate'] = pd.to_datetime(df_orders['creationDate'], format='%d/%m/%Y %H:%M')
df_orders['Hour']         = df_orders['creationDate'].dt.hour

dfOP = pd.merge(df_orders, df_product, how='left', on='Reference')

def fix_shoe_size(size):
    if pd.isna(size): return size
    size = float(size)
    if 20 < size < 200: return size / 10
    elif size >= 200:   return np.nan
    return size

dfOP['Size (US)'] = dfOP['Size (US)'].apply(fix_shoe_size)
dfOP.dropna(subset=['Size (US)'], inplace=True)
dfOP = dfOP[dfOP['quantity (units)'] > 0]

# Outlier baskılama YAPILMIYOR — gerçek operasyonel değerler korunuyor
for col in []:  # sadece tespit, baskılama yok
    replace_outlier(dfOP, col)

print(f"\n[✓] Temizlik tamamlandı. dfOP: {dfOP.shape}")
print("\n── grab_col_names (dfOP) ──")
cat_cols, num_cols, cat_but_car = grab_col_names(dfOP)

# ── Eksik Değer ───────────────────────────────────────────────
print("\n── Eksik Değer Kontrolü ──")
for name, df in [('Customer_Order',df_orders),('Product',df_product),
                 ('Picking_Wave',df_waves),('Storage_Location',df_storage)]:
    miss = df.isnull().sum().sum()
    print(f"  {name:<22} → {'✓ Temiz' if miss==0 else f'⚠ {miss} eksik'}")

# ── Depo Kat Dağılımı ─────────────────────────────────────────
print("\n── Depo Kat Dağılımı ──")
floor_counts = df_storage['z'].value_counts().sort_index()
for floor, count in floor_counts.items():
    print(f"  Kat {floor}: {count:>4} lokasyon")

# ── Sipariş Özeti ─────────────────────────────────────────────
print("\n── Sipariş Özeti ──")
items_per_order = df_orders.groupby('orderNumber')['Reference'].count()
print(f"  Toplam sipariş satırı : {len(df_orders):,}")
print(f"  Benzersiz sipariş no  : {df_orders['orderNumber'].nunique():,}")
print(f"  Benzersiz müşteri     : {df_orders['codCustomer'].nunique():,}")
print(f"  Benzersiz ürün        : {df_orders['Reference'].nunique():,}")
print(f"  Operatör sayısı       : {df_orders['operator'].nunique()}")
print(f"  Tarih aralığı         : {df_orders['creationDate'].min().date()} → "
      f"{df_orders['creationDate'].max().date()}")
print(f"  Sipariş başına ürün   : Ort={items_per_order.mean():.1f}  "
      f"Min={items_per_order.min()}  Max={items_per_order.max()}")

# ── Outlier Raporu ────────────────────────────────────────────
print("\n── Outlier Kontrolü (dfOP) ──")
num_cols_eda = ['quantity (units)', 'Size (US)', 'orderToCollect']
for col in num_cols_eda:
    if col not in dfOP.columns: continue
    low, up = outlier_thresholds(dfOP, col)
    n_out = ((dfOP[col] < low) | (dfOP[col] > up)).sum()
    print(f"  {col:<22}: {n_out} outlier (%{n_out/len(dfOP)*100:.2f}) — tespit edildi, korunuyor")

skew_val = skew(dfOP['quantity (units)'].dropna())
print(f"\n  Quantity Skewness: {skew_val:.2f} (sağa yatık)")

# ── EDA Görseli ───────────────────────────────────────────────
print("\n── EDA Görseli oluşturuluyor... ──")
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Faz 1 — EDA: Sipariş Toplama Veri Seti", fontsize=14, fontweight='bold')
abc_colors = {'A':'#e74c3c','B':'#f39c12','C':'#2ecc71'}

hourly = dfOP.groupby('Hour')['quantity (units)'].sum()
axes[0,0].bar(hourly.index, hourly.values, color='#3498db', alpha=0.8)
axes[0,0].set_title("Saate Göre Sipariş Hacmi", fontweight='bold')
axes[0,0].set_xlabel("Saat (0-23)"); axes[0,0].set_ylabel("Toplam Quantity")
axes[0,0].grid(axis='y', alpha=0.3)

abc_cnt = dfOP['ABCCOD'].value_counts()
axes[0,1].bar(abc_cnt.index, abc_cnt.values,
              color=[abc_colors.get(c,'gray') for c in abc_cnt.index], alpha=0.85)
axes[0,1].set_title("ABC Sınıf Dağılımı (Sipariş Satırı)", fontweight='bold')
axes[0,1].set_ylabel("Sipariş Satırı"); axes[0,1].grid(axis='y', alpha=0.3)

axes[0,2].hist(dfOP['quantity (units)'], bins=30, color='#9b59b6', alpha=0.8, edgecolor='white')
axes[0,2].set_title(f"Quantity Dağılımı (Skewness: {skew_val:.2f})", fontweight='bold')
axes[0,2].set_xlabel("Sipariş Miktarı"); axes[0,2].set_ylabel("Frekans")
axes[0,2].grid(axis='y', alpha=0.3)

corr_cols = ['quantity (units)', 'Size (US)', 'orderToCollect']
corr_cols = [c for c in corr_cols if c in dfOP.columns]
sns.heatmap(dfOP[corr_cols].corr(), annot=True, fmt='.2f',
            cmap='coolwarm', center=0, ax=axes[1,0])
axes[1,0].set_title("Korelasyon Matrisi", fontweight='bold')

daily = df_orders.groupby(df_orders['creationDate'].dt.date)['orderNumber'].nunique()
axes[1,1].plot(daily.index, daily.values, color='#9b59b6', lw=1.2)
axes[1,1].fill_between(daily.index, daily.values, alpha=0.15, color='#9b59b6')
axes[1,1].set_title("Günlük Sipariş Sayısı", fontweight='bold')
axes[1,1].tick_params(axis='x', rotation=30); axes[1,1].grid(True, alpha=0.3)

top10 = df_orders['Reference'].value_counts().head(10).sort_values()
axes[1,2].barh(top10.index, top10.values, color='#e67e22', alpha=0.85, edgecolor='white')
axes[1,2].set_title("En Çok Sipariş Edilen 10 Ürün", fontweight='bold')
axes[1,2].set_xlabel("Sipariş Sayısı"); axes[1,2].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/faz1_eda.png', dpi=120, bbox_inches='tight')
plt.close()
print("  [✓] outputs/faz1_eda.png")


# ════════════════════════════════════════════════════════════════
# FAZ 2 — MERGE PİPELİNE & FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("  FAZ 2: FEATURE ENGINEERING & WAVE MESAFESİ")
print("─"*65)

step1 = df_orders.merge(df_waves,
    left_on=['waveNumber','Reference','Size (US)'],
    right_on=['waveNumber','reference','Size (US)'],
    how='left', suffixes=('_order','_wave'))
step2 = step1.merge(df_product, on='Reference', how='left')
step2['locations'] = step2['locations'].str.strip()
step3 = step2.merge(df_storage,
    left_on='locations', right_on='originalLocation', how='left')
step4 = step3.dropna(subset=['x','y','z']).copy()
print(f"[✓] Merge pipeline: {step4.shape}")

lc_coords = df_nav.set_index('labels')[['x_nav','y_nav']].to_dict('index')

def find_nearest_lc(row):
    d = np.sqrt((df_nav['x_nav']-row['x'])**2 + (df_nav['y_nav']-row['y'])**2)
    return df_nav.loc[d.idxmin(), 'labels']

step4['nearest_lc'] = step4.apply(find_nearest_lc, axis=1)
print(f"[✓] LC ataması: {step4['nearest_lc'].nunique()} benzersiz LC")

wave_dist_series = step4.groupby('waveNumber')['nearest_lc'].apply(
    lambda l: calc_dist_lc(remove_dups(list(l)), lc_coords))
wave_dist_df = wave_dist_series.reset_index()
wave_dist_df.columns = ['waveNumber','total_distance']

df_model = (step4.merge(wave_dist_df, on='waveNumber', how='left')
            .groupby('waveNumber').agg(
                total_distance   =('total_distance',        'first'),
                total_items      =('quantityToPick (units)', 'sum'),
                unique_locations =('locations',              'nunique'),
                unique_products  =('reference',              'nunique'),
                unique_lc        =('nearest_lc',             'nunique'))
            .reset_index())

df_model['Dalga_Yogunlugu'] = df_model['total_items'] / df_model['unique_products']
df_model['Loc_Verimlilik']  = df_model['unique_products'] / df_model['unique_locations']

# Saatlik operatör yükü
saatlik_yuk = (step4.groupby(['operator_order','Hour'])['quantity (units)']
               .sum().reset_index()
               .rename(columns={'quantity (units)':'Saat_Basi_Yuk'}))

# Sipariş efor oranı
order_features = (dfOP.groupby('orderNumber')
                  .agg(Toplam_Miktar=('quantity (units)','sum'),
                       Satir_Sayisi=('Reference','count'),
                       Order_ABC_Diversity=('ABCCOD','nunique'))
                  .reset_index())
order_features['Siparis_Efor_Orani'] = (
    order_features['Toplam_Miktar'] / order_features['Satir_Sayisi'])

# Ziyaret sıklığı & raf popülerliği
ziyaret = step4['locations'].value_counts().reset_index()
ziyaret.columns = ['locations','Ziyaret_Sayisi']
urun_pop = df_orders.groupby('Reference')['quantity (units)'].sum().reset_index()
urun_pop.columns = ['reference','Siparis_Hacmi']

print(f"[✓] Feature engineering: df_model {df_model.shape}")
print(f"\n── df_model Özeti ──")
print(df_model[['total_distance','total_items','unique_locations',
                'unique_products','unique_lc','Dalga_Yogunlugu']].describe().round(2).to_string())

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Faz 2 — Feature Engineering", fontsize=13, fontweight='bold')
axes[0].scatter(df_model['unique_locations'], df_model['total_distance'],
                alpha=0.3, s=8, color='#3498db')
axes[0].set_xlabel("Unique Locations"); axes[0].set_ylabel("Total Distance (m)")
axes[0].set_title("Lokasyon Sayısı vs Mesafe", fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[1].scatter(df_model['Dalga_Yogunlugu'], df_model['total_distance'],
                alpha=0.3, s=8, color='#e74c3c')
axes[1].set_xlabel("Dalga Yoğunluğu"); axes[1].set_ylabel("Total Distance (m)")
axes[1].set_title("Dalga Yoğunluğu vs Mesafe", fontweight='bold')
axes[1].grid(True, alpha=0.3)
corr_f = ['total_distance','total_items','unique_locations','unique_products',
          'unique_lc','Dalga_Yogunlugu']
sns.heatmap(df_model[corr_f].corr(), annot=True, fmt='.2f',
            cmap='coolwarm', center=0, ax=axes[2])
axes[2].set_title("Feature Korelasyon Matrisi", fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/faz2_features.png', dpi=120, bbox_inches='tight')
plt.close()
print("  [✓] outputs/faz2_features.png")


# ════════════════════════════════════════════════════════════════
# FAZ 3 — ABC ANALİZİ
# ════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("  FAZ 3: ABC ANALİZİ — STOK SINIFLANDIRMASI & YERLEŞİM")
print("─"*65)

demand = df_orders['Reference'].value_counts().reset_index()
demand.columns = ['Reference','order_count']
demand['order_pct']      = demand['order_count'] / demand['order_count'].sum() * 100
demand['cumulative_pct'] = demand['order_pct'].cumsum()
demand['ABC_calculated'] = demand['cumulative_pct'].apply(
    lambda c: 'A' if c<=80 else ('B' if c<=95 else 'C'))
demand = demand.merge(df_product[['Reference','ABCCOD']], on='Reference', how='left')
demand.rename(columns={'ABCCOD':'ABC_original'}, inplace=True)

n_A = (demand['ABC_calculated']=='A').sum()
n_B = (demand['ABC_calculated']=='B').sum()
n_C = (demand['ABC_calculated']=='C').sum()

abc_summary = demand.groupby('ABC_calculated').agg(
    urun=('Reference','count'),
    toplam_siparis=('order_count','sum')).reset_index()
abc_summary['talep_pct'] = (abc_summary['toplam_siparis'] /
                             abc_summary['toplam_siparis'].sum() * 100).round(1)
print("── ABC Sınıflandırması (Pareto) ──")
print(abc_summary.to_string(index=False))

match_rate = (demand['ABC_calculated'] == demand['ABC_original']).mean() * 100
print(f"\n[!] Makale ABCCOD uyum oranı: %{match_rate:.1f}")
print("    → Veri bazlı ABC kullanılıyor (daha güvenilir)")

IO = np.array([66, -29, 1])
df_storage['dist_to_IO'] = (abs(df_storage['x']-IO[0]) +
                             abs(df_storage['y']-IO[1]) +
                             abs(df_storage['z']-IO[2]))
storage_sorted = df_storage.sort_values('dist_to_IO').reset_index(drop=True)

def assign_products(prods_df, locs_df, class_name):
    r = locs_df.copy().reset_index(drop=True)
    p = prods_df.reset_index(drop=True)
    r['Reference'] = None; r['order_count'] = None
    r['assigned_class'] = class_name
    for i, row in p.iterrows():
        if i < len(r):
            r.at[i,'Reference'] = row['Reference']
            r.at[i,'order_count'] = row['order_count']
    return r

abc_placement = pd.concat([
    assign_products(demand[demand['ABC_calculated']=='A'][['Reference','order_count']],
                    storage_sorted.iloc[:n_A], 'A'),
    assign_products(demand[demand['ABC_calculated']=='B'][['Reference','order_count']],
                    storage_sorted.iloc[n_A:n_A+n_B], 'B'),
    assign_products(demand[demand['ABC_calculated']=='C'][['Reference','order_count']],
                    storage_sorted.iloc[n_A+n_B:n_A+n_B+n_C], 'C'),
], ignore_index=True).dropna(subset=['Reference'])

current_avg   = df_storage['dist_to_IO'].mean()
optimized_avg = abc_placement['dist_to_IO'].mean()
abc_improve   = (current_avg - optimized_avg) / current_avg * 100

print(f"\n── Stok Yerleşim Sonuçları ──")
print(f"  Mevcut ort. IO mesafesi   : {current_avg:.1f} m")
print(f"  Optimize ort. IO mesafesi : {optimized_avg:.1f} m")
print(f"  Kazanım                   : ↓%{abc_improve:.1f}")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("Faz 3 — ABC Analizi & Stratejik Stok Yerleşimi", fontsize=13, fontweight='bold')
CLASS_COLORS = {'A':'#e74c3c','B':'#f39c12','C':'#2ecc71'}

ax = axes[0]; ax2 = ax.twinx()
bar_c = [CLASS_COLORS.get(c,'gray') for c in demand['ABC_calculated']]
ax.bar(range(len(demand)), demand['order_count'], color=bar_c, alpha=0.7, width=1.0)
ax2.plot(range(len(demand)), demand['cumulative_pct'], color='#2c3e50', lw=2)
ax2.axhline(80, color='#e74c3c', ls='--', lw=1.2)
ax2.axhline(95, color='#f39c12', ls='--', lw=1.2)
ax.set_xlabel("Ürünler (sıklık sırası)"); ax.set_ylabel("Sipariş Sayısı")
ax2.set_ylabel("Kümülatif Talep (%)")
ax.set_title("Pareto — ABC Sınıflandırması", fontweight='bold')
patches = [mpatches.Patch(color=v, label=f"Sınıf {k}") for k,v in CLASS_COLORS.items()]
ax2.legend(handles=patches, loc='center right', fontsize=8)
ax.grid(axis='y', alpha=0.3)

axes[1].scatter(df_storage['x'], df_storage['y'], s=3, color='#ecf0f1', alpha=0.4)
for cls, color in CLASS_COLORS.items():
    sub = abc_placement[abc_placement['assigned_class']==cls]
    axes[1].scatter(sub['x'], sub['y'], s=25, color=color, alpha=0.85, label=f"Sınıf {cls}")
axes[1].scatter(IO[0], IO[1], s=250, color='#2c3e50', marker='*', zorder=5, label='IO')
axes[1].set_title("Optimize Edilmiş Yerleşim", fontweight='bold')
axes[1].legend(markerscale=2, fontsize=8); axes[1].grid(True, alpha=0.2)

stages = ['Mevcut\n(Rastgele)','ABC\nYerleşimi']
vals   = [current_avg, optimized_avg]
bars   = axes[2].bar(stages, vals, color=['#e74c3c','#27ae60'],
                     width=0.4, edgecolor='white')
for b,v in zip(bars,vals):
    axes[2].text(b.get_x()+b.get_width()/2, b.get_height()+8,
                 f"{v:.0f}m", ha='center', va='bottom', fontsize=12, fontweight='bold')
axes[2].text(0.5, (current_avg+optimized_avg)/2,
             f"↓%{abc_improve:.1f}", ha='center', fontsize=13,
             color='#27ae60', fontweight='bold',
             transform=axes[2].get_xaxis_transform())
axes[2].set_ylabel("Ort. IO Mesafesi (m)")
axes[2].set_title("Mevcut vs Optimize", fontweight='bold')
axes[2].set_ylim(0, current_avg*1.25); axes[2].grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/faz3_abc.png', dpi=120, bbox_inches='tight')
plt.close()
print("  [✓] outputs/faz3_abc.png")


# ════════════════════════════════════════════════════════════════
# FAZ 4 — APRİORİ BİRLİKTELİK KURALLARI
# ════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("  FAZ 4: APRİORİ — BİRLİKTELİK KURALLARI")
print("─"*65)

basket_raw   = df_orders.groupby('orderNumber')['Reference'].apply(list)
basket_multi = basket_raw[basket_raw.apply(len) >= 2].reset_index(drop=True)
te = TransactionEncoder()
basket_df = pd.DataFrame(te.fit_transform(basket_multi.tolist()), columns=te.columns_)

MIN_SUPPORT = 0.004; MIN_CONFIDENCE = 0.10; MIN_LIFT = 1.2
freq_items = apriori(basket_df, min_support=MIN_SUPPORT, use_colnames=True, max_len=3)
rules = association_rules(freq_items, metric='lift',
                          min_threshold=MIN_LIFT, num_itemsets=len(freq_items))
rules = rules[rules['confidence'] >= MIN_CONFIDENCE].sort_values('lift', ascending=False).reset_index(drop=True)

STRONG_LIFT = 3.0
strong_rules = rules[rules['lift'] >= STRONG_LIFT]

print(f"── Apriori Sonuçları ──")
print(f"  Frequent itemset       : {len(freq_items):,}")
print(f"  Toplam kural           : {len(rules):,}")
print(f"  Güçlü kural (Lift≥{STRONG_LIFT}) : {len(strong_rules):,}")

# ABC sınıf etiketleme
abc_cls_map = df_product.set_index('Reference')['ABCCOD'].to_dict()
rules['ant_class'] = rules['antecedents'].apply(
    lambda x: abc_cls_map.get(list(x)[0],'?') if len(x)==1 else 'mixed')
rules['con_class'] = rules['consequents'].apply(
    lambda x: abc_cls_map.get(list(x)[0],'?') if len(x)==1 else 'mixed')
rules['pair_class'] = rules['ant_class'] + '→' + rules['con_class']

print(f"\n  Top 5 kural:")
for _, r in rules.head(5).iterrows():
    print(f"    {list(r['antecedents'])} → {list(r['consequents'])}"
          f"  lift={r['lift']:.2f}  sup={r['support']:.4f}")

# Proximity pairs CSV
prox_pairs = []
for _, r in strong_rules.iterrows():
    items = list(r['antecedents']) + list(r['consequents'])
    for i in range(len(items)):
        for j in range(i+1, len(items)):
            prox_pairs.append({'product_A':items[i],'product_B':items[j],
                               'lift':r['lift'],'support':r['support']})
if prox_pairs:
    prox_df = (pd.DataFrame(prox_pairs)
               .groupby(['product_A','product_B'])
               .agg(avg_lift=('lift','mean'), co_occurrence=('support','count'))
               .reset_index().sort_values('avg_lift', ascending=False))
    prox_df.to_csv('outputs/proximity_pairs.csv', index=False)

rules_out = rules[['antecedents','consequents','support','confidence','lift',
                   'ant_class','con_class']].copy()
rules_out['antecedents'] = rules_out['antecedents'].apply(lambda x: ', '.join(list(x)))
rules_out['consequents'] = rules_out['consequents'].apply(lambda x: ', '.join(list(x)))
rules_out.to_csv('outputs/association_rules.csv', index=False)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Faz 4 — Apriori Birliktelik Kuralları", fontsize=13, fontweight='bold')
sc = axes[0].scatter(rules['support'], rules['confidence'],
                     c=rules['lift'], cmap='YlOrRd', s=15, alpha=0.6)
plt.colorbar(sc, ax=axes[0], label='Lift')
axes[0].set_xlabel("Support"); axes[0].set_ylabel("Confidence")
axes[0].set_title("Support × Confidence (renk=Lift)", fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[1].hist(rules['lift'], bins=30, color='#3498db', edgecolor='white', alpha=0.85)
axes[1].axvline(STRONG_LIFT, color='#e74c3c', ls='--', lw=1.5,
                label=f'Güçlü eşik ({STRONG_LIFT})')
axes[1].set_xlabel("Lift Değeri"); axes[1].set_ylabel("Kural Sayısı")
axes[1].set_title("Lift Dağılımı", fontweight='bold')
axes[1].legend(fontsize=9); axes[1].grid(axis='y', alpha=0.3)
top_pairs_cls = rules['pair_class'].value_counts().head(8)
clr_b = ['#e74c3c' if 'A' in p else '#f39c12' if 'B' in p else '#2ecc71'
          for p in top_pairs_cls.index]
top_pairs_cls.plot(kind='barh', ax=axes[2], color=clr_b, edgecolor='white')
axes[2].set_xlabel("Kural Sayısı")
axes[2].set_title("ABC Sınıfları Arası\nBirliktelik Kuralları", fontweight='bold')
axes[2].grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/faz4_apriori.png', dpi=120, bbox_inches='tight')
plt.close()
print("  [✓] outputs/faz4_apriori.png")
print("  [✓] outputs/association_rules.csv")


# ════════════════════════════════════════════════════════════════
# FAZ 5 — APRİORİ + ABC BİRLEŞİK OPTİMİZASYON (ÖZGİN)
# ════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("  FAZ 5: APRİORİ + ABC BİRLEŞİK OPTİMİZASYON (ÖZGİN)")
print("─"*65)
print("""
  YAKLAŞIM:
  Katman 1 — APRİORİ: Yüksek lift çiftlerinden Union-Find ile
             proximity cluster oluşturulur. Cluster centroid
             sıralaması guided_seed olarak ABC'ye verilir.
  Katman 2 — ABC ALGORİTMASI: Apriori-guided başlangıç rotasıyla
             LC permütasyonu optimize edilir.
  Sonuç    : abc_optimized_distance → df_model'e eklenir.
""")

# ── Union-Find proximity cluster ──────────────────────────────
prod_loc_map = abc_placement.set_index('Reference')[['x','y']].to_dict('index')
parent = {}
def find_p(x):
    if x not in parent: parent[x] = x
    if parent[x] != x: parent[x] = find_p(parent[x])
    return parent[x]
def union_p(x, y): parent[find_p(x)] = find_p(y)

for _, r in strong_rules.iterrows():
    items = list(r['antecedents']) + list(r['consequents'])
    for i in range(len(items)):
        for j in range(i+1, len(items)):
            union_p(items[i], items[j])

clusters = defaultdict(list)
for ref in abc_placement['Reference'].dropna():
    clusters[find_p(ref) if ref in parent else ref].append(ref)

cluster_centroids = {}
for cid, members in clusters.items():
    valid = [m for m in members if m in prod_loc_map]
    if not valid: continue
    cx = np.mean([prod_loc_map[m]['x'] for m in valid])
    cy = np.mean([prod_loc_map[m]['y'] for m in valid])
    cluster_centroids[cid] = {
        'dist': np.sqrt((cx-IO[0])**2 + (cy-IO[1])**2),
        'members': members
    }

sorted_cls = sorted(cluster_centroids.items(), key=lambda x: x[1]['dist'])
guided_products = []
for _, info in sorted_cls:
    guided_products.extend(info['members'])

multi_clusters = {k:v for k,v in clusters.items() if len(v)>=2}
print(f"── Proximity Cluster Sonuçları ──")
print(f"  Toplam cluster    : {len(clusters)}")
print(f"  2+ ürünlü cluster : {len(multi_clusters)}")
if multi_clusters:
    largest = max(multi_clusters.values(), key=len)
    print(f"  En büyük cluster  : {len(largest)} ürün")

# ── Wave bazlı greedy & ABC optimize ─────────────────────────
wave_lc = step4.groupby('waveNumber')['nearest_lc'].apply(
    lambda l: remove_dups(list(l)))

print("\n  Tüm waveler için mesafe hesaplanıyor...")
greedy_d_map = {}
abc_d_map    = {}
history_sample = None

for wid, lc_list in wave_lc.items():
    gr = greedy_lc_route(lc_list, lc_coords)
    greedy_d_map[wid] = calc_dist_lc(gr, lc_coords)
    if len(set(lc_list)) >= 2:
        d, _, hist = abc_optimize_lc(lc_list, lc_coords,
                                     colony_size=20, max_cycles=150,
                                     guided_seed=lc_list)
        abc_d_map[wid] = d
        if history_sample is None:
            history_sample = hist
    else:
        abc_d_map[wid] = greedy_d_map[wid]

df_model['greedy_distance'] = df_model['waveNumber'].map(greedy_d_map)
df_model['abc_optimized']   = df_model['waveNumber'].map(abc_d_map)
df_model['improvement_pct'] = ((df_model['greedy_distance'] - df_model['abc_optimized']) /
                                df_model['greedy_distance'] * 100).clip(lower=0)

print(f"\n── Apriori+ABC Optimizasyon Sonuçları ──")
print(f"  Mevcut (LC sıralı) ort.  : {df_model['total_distance'].mean():.1f} m")
print(f"  Greedy ort.              : {df_model['greedy_distance'].mean():.1f} m")
print(f"  ABC-Optimized ort.       : {df_model['abc_optimized'].mean():.1f} m")
print(f"  ABC vs Greedy iyileşme   : %{df_model['improvement_pct'].mean():.2f}")
print(f"  ABC > Greedy olan wave   : "
      f"{(df_model['abc_optimized']<df_model['greedy_distance']).sum():,}/"
      f"{len(df_model):,} "
      f"(%{(df_model['abc_optimized']<df_model['greedy_distance']).mean()*100:.1f})")
print(f"  Max iyileşme             : %{df_model['improvement_pct'].max():.2f}")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Faz 5 — Apriori + ABC Birleşik Optimizasyon (Özgün)",
             fontsize=13, fontweight='bold')
if history_sample:
    axes[0].plot(history_sample, color='#27ae60', lw=2, label='ABC-Guided')
    axes[0].set_xlabel("İterasyon"); axes[0].set_ylabel("Rota Mesafesi (m)")
    axes[0].set_title("ABC Yakınsama Eğrisi\n(Örnek Wave)", fontweight='bold')
    axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)

axes[1].hist(df_model['improvement_pct'], bins=40, color='#27ae60',
             alpha=0.8, edgecolor='white')
axes[1].axvline(df_model['improvement_pct'].mean(), color='red', lw=2, ls='--',
                label=f"Ort. %{df_model['improvement_pct'].mean():.2f}")
axes[1].axvline(df_model['improvement_pct'].median(), color='orange', lw=1.5, ls='--',
                label=f"Medyan %{df_model['improvement_pct'].median():.2f}")
axes[1].set_xlabel("İyileşme (%)"); axes[1].set_ylabel("Wave Sayısı")
axes[1].set_title("ABC-Guided vs Greedy\nİyileşme Dağılımı", fontweight='bold')
axes[1].legend(fontsize=9); axes[1].grid(axis='y', alpha=0.3)

plot_data = [df_model['total_distance'], df_model['greedy_distance'],
             df_model['abc_optimized']]
bp = axes[2].boxplot(plot_data, labels=['Mevcut\n(LC sıralı)','Greedy','ABC\nGuided'],
                     patch_artist=True, medianprops=dict(color='black', lw=2))
for patch, col in zip(bp['boxes'], ['#e74c3c','#f39c12','#27ae60']):
    patch.set_facecolor(col); patch.set_alpha(0.7)
axes[2].set_ylabel("Rota Mesafesi (m)")
axes[2].set_title("Mesafe Dağılımı\nMevcut vs Greedy vs ABC", fontweight='bold')
axes[2].grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/faz5_apriori_abc.png', dpi=120, bbox_inches='tight')
plt.close()
print("  [✓] outputs/faz5_apriori_abc.png")


# ════════════════════════════════════════════════════════════════
# FAZ 6 — HİPERPARAMETRE OPTİMİZASYONU
#          Grid Search + ABC Arı Algoritması (Karaboğa Orijinal)
# ════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("  FAZ 6: HİPERPARAMETRE OPTİMİZASYONU")
print("  Grid Search  vs  ABC Arı Algoritması (Karaboğa 2005)")
print("─"*65)
print("""
  Optimize edilecek parametreler:
    colony_size : Toplam arı sayısı       → [10, 60]
    limit_mult  : Scout eşiği çarpanı     → [0.5, 2.0]
    max_cycles  : İterasyon sayısı        → [100, 500]

  Yöntem 1 — Grid Search    : 27 kombinasyonu brute-force tarar
  Yöntem 2 — ABC-HP         : Karaboğa (2005) orijinal formülü
                              x_new = x_i + phi*(x_i - x_k)
                              phi ∈ [-1,1]  (sürekli uzay)
                              Her food source = parametre vektörü
                              Fitness = ABC rota optimizasyon sonucu

  NOT: ABC-HP burada Karaboğa'nın orijinal sürekli uzay
       formülasyonuyla çalışır — rota optimizasyonundaki
       kombinatoryal versiyondan farklıdır.
""")

# ── Ortak test seti ──────────────────────────────────────────
WAVE_SIZES_TEST = [5, 10, 15]
N_WAVES_PER     = 8
wave_size_map   = wave_lc.apply(len)

test_wave_data = []
for wave_n in WAVE_SIZES_TEST:
    wids = wave_size_map[wave_size_map == wave_n].index.tolist()[:N_WAVES_PER]
    for wid in wids:
        if wid in wave_lc and len(wave_lc[wid]) >= 2:
            test_wave_data.append(wave_lc[wid])

print(f"  Test wave sayısı: {len(test_wave_data)}")

def evaluate_hp(colony_size, limit_mult, max_cycles):
    """
    Verilen hiperparametrelerle ABC rota optimizasyonu çalıştır.
    Döndürür: tüm test wave'lerindeki ort. mesafe (fitness kriteri).
    """
    dists = []
    for lc_list in test_wave_data:
        d, _, _ = abc_optimize_lc(
            lc_list, lc_coords,
            colony_size=int(colony_size),
            max_cycles=int(max_cycles),
            limit_mult=float(limit_mult),
            guided_seed=lc_list
        )
        dists.append(d)
    return float(np.mean(dists))


# ════════════════════════════════════════════════════════════════
# YÖNTEM 1 — GRID SEARCH
# ════════════════════════════════════════════════════════════════
print("\n── Yöntem 1: Grid Search ──")

PARAM_GRID = {
    'colony_size': [10, 20, 40],
    'limit_mult':  [0.5, 1.0, 2.0],
    'max_cycles':  [100, 300, 500],
}

hp_results = []
t_grid_start = time.time()

for cs, lm, mc in itertools.product(
    PARAM_GRID['colony_size'],
    PARAM_GRID['limit_mult'],
    PARAM_GRID['max_cycles']
):
    avg_d = evaluate_hp(cs, lm, mc)
    hp_results.append({
        'colony_size': cs, 'limit_mult': lm,
        'max_cycles': mc, 'avg_dist': round(avg_d, 1)
    })

t_grid = time.time() - t_grid_start
hp_df = pd.DataFrame(hp_results).sort_values('avg_dist')

best_grid    = hp_df.iloc[0]
GRID_COLONY  = int(best_grid.colony_size)
GRID_LIMIT   = float(best_grid.limit_mult)
GRID_CYCLES  = int(best_grid.max_cycles)
GRID_DIST    = float(best_grid.avg_dist)

print(f"  Denenen kombinasyon : {len(hp_results)}")
print(f"  Süre                : {t_grid:.1f}s")
print(f"  En iyi parametre    : colony={GRID_COLONY}, "
      f"limit={GRID_LIMIT}, cycles={GRID_CYCLES}")
print(f"  En iyi avg_dist     : {GRID_DIST:.1f} m")
print(f"\n  Top 5:")
print(hp_df.head(5).to_string(index=False))


# ════════════════════════════════════════════════════════════════
# YÖNTEM 2 — ABC HİPERPARAMETRE OPTİMİZASYONU
#            Karaboğa (2005) Orijinal Sürekli Uzay Formülasyonu
# ════════════════════════════════════════════════════════════════
print("\n── Yöntem 2: ABC Hiperparametre Optimizasyonu ──")
print("  (Karaboğa 2005 — Orijinal Sürekli Uzay ABC)")

# Parametre uzayı sınırları
HP_BOUNDS = np.array([
    [10,  60],    # colony_size
    [0.5,  2.0],  # limit_mult
    [100, 500],   # max_cycles
])
HP_DIM = len(HP_BOUNDS)

# ABC-HP ayarları (küçük ama anlamlı)
HP_FOOD_N  = 10   # food source sayısı
HP_LIMIT   = HP_FOOD_N * HP_DIM   # scout eşiği
HP_CYCLES  = 30   # iterasyon

def hp_decode(vec):
    """[0,1]^D vektörünü gerçek parametre aralığına çevir."""
    return HP_BOUNDS[:, 0] + vec * (HP_BOUNDS[:, 1] - HP_BOUNDS[:, 0])

def hp_fitness(vec):
    """
    Fitness fonksiyonu: düşük mesafe = yüksek fitness.
    Karaboğa'nın nectar amount formülü:
      fit(f) = 1/(1+f)  eğer f >= 0
    """
    params = hp_decode(np.clip(vec, 0, 1))
    dist   = evaluate_hp(params[0], params[1], params[2])
    return 1.0 / (1.0 + dist)   # Karaboğa orijinal fitness

def hp_perturb(xi, xk, phi):
    """
    Karaboğa (2005) orijinal perturbation formülü:
      x_new_j = x_i_j + phi_j * (x_i_j - x_k_j)
    phi ∈ [-1, 1] rastgele
    Sınırların dışına çıkarsa [0,1]'e kliple.
    """
    return np.clip(xi + phi * (xi - xk), 0, 1)

# ── ABC-HP Başlatma (initial) ─────────────────────────────────
random.seed(SEED); np.random.seed(SEED)
hp_foods  = [np.random.uniform(0, 1, HP_DIM) for _ in range(HP_FOOD_N)]
hp_fits   = [hp_fitness(f) for f in hp_foods]
hp_trial  = [0] * HP_FOOD_N

best_hp_idx  = int(np.argmax(hp_fits))
best_hp_vec  = hp_foods[best_hp_idx].copy()
best_hp_fit  = hp_fits[best_hp_idx]
best_hp_dist = evaluate_hp(*hp_decode(best_hp_vec))

hp_history   = [best_hp_dist]   # convergence için

print(f"  Food source : {HP_FOOD_N}")
print(f"  Limit       : {HP_LIMIT}")
print(f"  Max cycle   : {HP_CYCLES}")
print(f"  Başlangıç best dist: {best_hp_dist:.1f} m")

t_abc_hp_start = time.time()

for cycle in range(HP_CYCLES):

    # ── Employed Bees ──────────────────────────────────────────
    for i in range(HP_FOOD_N):
        # Rastgele farklı bir food source seç (k ≠ i)
        k = random.choice([j for j in range(HP_FOOD_N) if j != i])
        # Rastgele bir boyut seç
        j = random.randint(0, HP_DIM - 1)
        phi = random.uniform(-1, 1)

        # Karaboğa orijinal perturbation — sadece j. boyut değişir
        new_vec    = hp_foods[i].copy()
        new_vec[j] = hp_perturb(hp_foods[i][j], hp_foods[k][j], phi)
        new_vec    = np.clip(new_vec, 0, 1)

        new_fit = hp_fitness(new_vec)

        # Greedy selection
        if new_fit > hp_fits[i]:
            hp_foods[i] = new_vec
            hp_fits[i]  = new_fit
            hp_trial[i] = 0
        else:
            hp_trial[i] += 1

    # ── Onlooker Bees (roulette wheel) ────────────────────────
    total_fit = sum(hp_fits)
    probs = [f / total_fit for f in hp_fits] if total_fit > 0 \
            else [1/HP_FOOD_N] * HP_FOOD_N

    for _ in range(HP_FOOD_N):
        i = random.choices(range(HP_FOOD_N), weights=probs, k=1)[0]
        k = random.choice([j for j in range(HP_FOOD_N) if j != i])
        j = random.randint(0, HP_DIM - 1)
        phi = random.uniform(-1, 1)

        new_vec    = hp_foods[i].copy()
        new_vec[j] = hp_perturb(hp_foods[i][j], hp_foods[k][j], phi)
        new_vec    = np.clip(new_vec, 0, 1)

        new_fit = hp_fitness(new_vec)
        if new_fit > hp_fits[i]:
            hp_foods[i] = new_vec
            hp_fits[i]  = new_fit
            hp_trial[i] = 0
        else:
            hp_trial[i] += 1

    # ── Memorize Best ──────────────────────────────────────────
    bi = int(np.argmax(hp_fits))
    if hp_fits[bi] > best_hp_fit:
        best_hp_fit = hp_fits[bi]
        best_hp_vec = hp_foods[bi].copy()
        best_hp_dist = evaluate_hp(*hp_decode(best_hp_vec))

    hp_history.append(best_hp_dist)

    # ── Scout Bees ─────────────────────────────────────────────
    for i in range(HP_FOOD_N):
        if hp_trial[i] > HP_LIMIT:
            hp_foods[i]  = np.random.uniform(0, 1, HP_DIM)
            hp_fits[i]   = hp_fitness(hp_foods[i])
            hp_trial[i]  = 0

t_abc_hp = time.time() - t_abc_hp_start

# ── ABC-HP Sonucu ─────────────────────────────────────────────
best_params_decoded = hp_decode(best_hp_vec)
ABC_COLONY  = int(round(best_params_decoded[0]))
ABC_LIMIT   = round(float(best_params_decoded[1]), 2)
ABC_CYCLES  = int(round(best_params_decoded[2]))
ABC_HP_DIST = best_hp_dist

print(f"\n  Süre                : {t_abc_hp:.1f}s")
print(f"  Toplam değerlendirme: {HP_FOOD_N * HP_CYCLES * 2} (employed+onlooker)")
print(f"  En iyi parametre    : colony={ABC_COLONY}, "
      f"limit={ABC_LIMIT}, cycles={ABC_CYCLES}")
print(f"  En iyi avg_dist     : {ABC_HP_DIST:.1f} m")

# ── Karşılaştırma ─────────────────────────────────────────────
print(f"\n── Grid Search vs ABC-HP Karşılaştırması ──")
print(f"  {'Yöntem':<22} {'Deneme':>8} {'Süre(s)':>9} "
      f"{'Best Dist':>11} {'Parametre'}")
print(f"  {'─'*70}")
print(f"  {'Grid Search':<22} {len(hp_results):>8} {t_grid:>9.1f} "
      f"{GRID_DIST:>10.1f}m  "
      f"cs={GRID_COLONY}, lm={GRID_LIMIT}, mc={GRID_CYCLES}")
print(f"  {'ABC-HP (Karaboğa)':<22} {HP_FOOD_N*HP_CYCLES*2:>8} {t_abc_hp:>9.1f} "
      f"{ABC_HP_DIST:>10.1f}m  "
      f"cs={ABC_COLONY}, lm={ABC_LIMIT}, mc={ABC_CYCLES}")

diff = GRID_DIST - ABC_HP_DIST
print(f"\n  Fark: {diff:+.1f} m  "
      f"({'ABC-HP daha iyi' if diff > 0 else 'Grid Search daha iyi' if diff < 0 else 'Eşit'})")

# ── Optimal parametre seç (ikisinden en iyisi) ────────────────
if ABC_HP_DIST <= GRID_DIST:
    OPTIMAL_COLONY = ABC_COLONY
    OPTIMAL_LIMIT  = ABC_LIMIT
    OPTIMAL_CYCLES = ABC_CYCLES
    OPTIMAL_METHOD = "ABC-HP"
    OPTIMAL_DIST   = ABC_HP_DIST
else:
    OPTIMAL_COLONY = GRID_COLONY
    OPTIMAL_LIMIT  = GRID_LIMIT
    OPTIMAL_CYCLES = GRID_CYCLES
    OPTIMAL_METHOD = "Grid Search"
    OPTIMAL_DIST   = GRID_DIST

print(f"\n  → Seçilen yöntem: {OPTIMAL_METHOD}")
print(f"  → Optimal: colony={OPTIMAL_COLONY}, "
      f"limit={OPTIMAL_LIMIT}, cycles={OPTIMAL_CYCLES}")

optimal_json = {
    'colony_size':    OPTIMAL_COLONY,
    'limit_mult':     OPTIMAL_LIMIT,
    'max_cycles':     OPTIMAL_CYCLES,
    'avg_dist':       OPTIMAL_DIST,
    'method':         OPTIMAL_METHOD,
    'grid_best_dist': GRID_DIST,
    'abc_hp_best_dist': ABC_HP_DIST,
}
with open('outputs/optimal_params.json', 'w') as f:
    json.dump(optimal_json, f, indent=2)

# ── Görselleştirme ────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Faz 6 — Hiperparametre Optimizasyonu\n"
             "Grid Search vs ABC Arı Algoritması (Karaboğa 2005)",
             fontsize=13, fontweight='bold')

# 6a. Grid Search parametre etkileri — colony_size
ax = axes[0, 0]
for wave_n in WAVE_SIZES_TEST:
    sub = [r for r in hp_results if True]  # tüm sonuçlar
effect_cs = hp_df.groupby('colony_size')['avg_dist'].mean()
effect_lm = hp_df.groupby('limit_mult')['avg_dist'].mean()
effect_mc = hp_df.groupby('max_cycles')['avg_dist'].mean()
ax.plot(effect_cs.index, effect_cs.values, 'o-', color='#3498db',
        lw=2, markersize=7, label='colony_size')
ax.set_xlabel("colony_size"); ax.set_ylabel("Ort. Mesafe (m)")
ax.set_title("Grid Search — colony_size Etkisi", fontweight='bold')
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(effect_lm.index, effect_lm.values, 's-', color='#e74c3c',
        lw=2, markersize=7)
ax.set_xlabel("limit_mult"); ax.set_ylabel("Ort. Mesafe (m)")
ax.set_title("Grid Search — limit_mult Etkisi", fontweight='bold')
ax.grid(True, alpha=0.3)

ax = axes[0, 2]
ax.plot(effect_mc.index, effect_mc.values, '^-', color='#27ae60',
        lw=2, markersize=7)
ax.set_xlabel("max_cycles"); ax.set_ylabel("Ort. Mesafe (m)")
ax.set_title("Grid Search — max_cycles Etkisi", fontweight='bold')
ax.grid(True, alpha=0.3)

# 6b. ABC-HP convergence
ax = axes[1, 0]
ax.plot(hp_history, color='#9b59b6', lw=2.5, label='ABC-HP')
ax.axhline(GRID_DIST, color='#e67e22', ls='--', lw=1.8,
           label=f'Grid Search best: {GRID_DIST:.1f}m')
ax.axhline(ABC_HP_DIST, color='#9b59b6', ls=':', lw=1.5,
           label=f'ABC-HP best: {ABC_HP_DIST:.1f}m')
ax.set_xlabel("Cycle"); ax.set_ylabel("Best Avg Distance (m)")
ax.set_title("ABC-HP Yakınsama Eğrisi\n(Karaboğa Orijinal Formül)",
             fontweight='bold')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

# 6c. Grid Search dağılımı scatter
ax = axes[1, 1]
sc = ax.scatter(hp_df['colony_size'], hp_df['avg_dist'],
                c=hp_df['max_cycles'], cmap='YlOrRd', s=60, alpha=0.7)
plt.colorbar(sc, ax=ax, label='max_cycles')
ax.scatter(GRID_COLONY, GRID_DIST, s=300, color='#e74c3c',
           marker='*', zorder=5, label=f'Grid Best: {GRID_DIST:.0f}m')
ax.scatter(ABC_COLONY, ABC_HP_DIST, s=300, color='#9b59b6',
           marker='D', zorder=5, label=f'ABC-HP Best: {ABC_HP_DIST:.0f}m')
ax.set_xlabel("colony_size"); ax.set_ylabel("Avg Distance (m)")
ax.set_title("Grid Search Sonuçları\n(renk=max_cycles)", fontweight='bold')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# 6d. Karşılaştırma özet
ax = axes[1, 2]; ax.axis('off')
tbl_data = [
    ['Metrik', 'Grid Search', 'ABC-HP'],
    ['Deneme sayısı', str(len(hp_results)),
     str(HP_FOOD_N * HP_CYCLES * 2)],
    ['Süre (s)', f'{t_grid:.1f}', f'{t_abc_hp:.1f}'],
    ['Best avg_dist (m)', f'{GRID_DIST:.1f}', f'{ABC_HP_DIST:.1f}'],
    ['colony_size', str(GRID_COLONY), str(ABC_COLONY)],
    ['limit_mult', str(GRID_LIMIT), str(ABC_LIMIT)],
    ['max_cycles', str(GRID_CYCLES), str(ABC_CYCLES)],
    ['Yöntem', 'Brute-force', 'Karaboğa 2005\n(sürekli uzay)'],
]
tbl = ax.table(cellText=tbl_data[1:], colLabels=tbl_data[0],
               cellLoc='center', loc='center', bbox=[0, 0.05, 1, 0.9])
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5)
tbl.auto_set_column_width([0, 1, 2])
for j in range(3):
    tbl[0, j].set_facecolor('#2c3e50')
    tbl[0, j].set_text_props(color='white', fontweight='bold')
# Kazanan sütunu vurgula
winner_col = 2 if ABC_HP_DIST <= GRID_DIST else 1
for i in range(1, len(tbl_data)):
    tbl[i, winner_col].set_facecolor('#d5f5e3')
ax.set_title("Grid Search vs ABC-HP Karşılaştırması",
             fontweight='bold', pad=12)

plt.tight_layout()
plt.savefig('outputs/faz6_hyperparameter.png', dpi=120, bbox_inches='tight')
plt.close()
print("  [✓] outputs/faz6_hyperparameter.png")
print("  [✓] outputs/optimal_params.json")


# ════════════════════════════════════════════════════════════════
# FAZ 7 — ML MODELİ
# ════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("  FAZ 7: ML MODELİ — TOPLAM MESAFE TAHMİNİ")
print("─"*65)
print("""
  Hedef   : abc_optimized (Apriori+ABC ile optimize wave mesafesi)
  Feature : total_items, unique_locations, unique_lc,
            unique_products, Dalga_Yogunlugu
  Model   : Linear Regression + Random Forest (5-Fold CV)
""")

df_ml = df_model.dropna(subset=['abc_optimized','total_items',
                                 'unique_locations','unique_products',
                                 'unique_lc','Dalga_Yogunlugu']).copy()
df_ml = df_ml[df_ml['abc_optimized'] > 0]

print(f"── Outlier Kontrolü (df_model) ──")
for col in ['total_distance','total_items','unique_locations',
            'unique_products','unique_lc']:
    if col not in df_ml.columns: continue
    low, up = outlier_thresholds(df_ml, col)
    n_out = ((df_ml[col]<low)|(df_ml[col]>up)).sum()
    print(f"  {col:<22}: {n_out} outlier (%{n_out/len(df_ml)*100:.2f})")

FEATURES = ['total_items','unique_locations','unique_lc',
            'unique_products','Dalga_Yogunlugu']
X = df_ml[FEATURES]
y = df_ml['abc_optimized']

cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {'MAE':'neg_mean_absolute_error',
           'RMSE':'neg_root_mean_squared_error', 'R2':'r2'}

lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=200, max_depth=10,
                            random_state=SEED, n_jobs=-1)

lr_cv = cross_validate(lr, X, y, cv=cv, scoring=scoring)
rf_cv = cross_validate(rf, X, y, cv=cv, scoring=scoring)

print(f"\n── 5-Fold Cross Validation ──")
print(f"  {'Model':<22} {'MAE':>9} {'RMSE':>9} {'R²':>9}")
print(f"  {'─'*52}")
print(f"  {'Linear Regression':<22} {-lr_cv['test_MAE'].mean():>9.2f} "
      f"{-lr_cv['test_RMSE'].mean():>9.2f} {lr_cv['test_R2'].mean():>9.4f}")
print(f"  {'Random Forest':<22} {-rf_cv['test_MAE'].mean():>9.2f} "
      f"{-rf_cv['test_RMSE'].mean():>9.2f} {rf_cv['test_R2'].mean():>9.4f}")

print(f"\n── Random Forest 5-Fold Detay ──")
for fold in range(5):
    print(f"  Fold {fold+1}: MAE={-rf_cv['test_MAE'][fold]:.2f}  "
          f"RMSE={-rf_cv['test_RMSE'][fold]:.2f}  "
          f"R²={rf_cv['test_R2'][fold]:.4f}")
print(f"  {'─'*50}")
print(f"  Ort.: MAE={-rf_cv['test_MAE'].mean():.2f}  "
      f"RMSE={-rf_cv['test_RMSE'].mean():.2f}  "
      f"R²={rf_cv['test_R2'].mean():.4f}")
print(f"  Std : MAE={rf_cv['test_MAE'].std():.2f}  "
      f"RMSE={rf_cv['test_RMSE'].std():.2f}  "
      f"R²={rf_cv['test_R2'].std():.4f}")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
lr.fit(X_tr, y_tr); rf.fit(X_tr, y_tr)
y_pred_lr = lr.predict(X_te)
y_pred_rf = rf.predict(X_te)

# RF modelini kaydet → backend/app.py kullanır
import pickle
with open('outputs/rf_model.pkl', 'wb') as _f:
    pickle.dump(rf, _f)
print("  [✓] outputs/rf_model.pkl kaydedildi → Flask API kullanacak")

print(f"\n── Hold-Out Test (80/20) ──")
print(f"  Train: {len(X_tr):,} | Test: {len(X_te):,}")
print(f"\n  {'Model':<22} {'MAE':>9} {'RMSE':>9} {'R²':>9} {'MAPE%':>8}")
print(f"  {'─'*62}")
for name, y_p in [('Linear Regression',y_pred_lr),('Random Forest',y_pred_rf)]:
    mae  = mean_absolute_error(y_te, y_p)
    rmse = mean_squared_error(y_te, y_p)**0.5
    r2   = r2_score(y_te, y_p)
    mape = np.mean(np.abs((y_te-y_p)/(y_te+1e-9))*100)
    print(f"  {name:<22} {mae:>9.2f} {rmse:>9.2f} {r2:>9.4f} {mape:>8.2f}%")

fi_df = pd.DataFrame({'Feature':FEATURES, 'Importance':rf.feature_importances_})
fi_df = fi_df.sort_values('Importance', ascending=False)
print(f"\n── Random Forest Feature Importance ──")
for _, row in fi_df.iterrows():
    bar = '█' * int(row['Importance']*50)
    print(f"  {row['Feature']:<22}: {row['Importance']:.4f}  {bar}")

new_wave = pd.DataFrame({'total_items':[15],'unique_locations':[11],
                          'unique_lc':[8],'unique_products':[10],
                          'Dalga_Yogunlugu':[1.5]})
pred = rf.predict(new_wave)[0]
print(f"\n  Örnek tahmin (15 ürün, 11 lokasyon, 8 LC): {pred:.1f} m")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Faz 7 — ML Modeli: ABC-Optimized Mesafe Tahmini",
             fontsize=13, fontweight='bold')

# CV R² bar
names_ml = ['Linear\nRegression','Random\nForest']
r2_cvs   = [lr_cv['test_R2'].mean(), rf_cv['test_R2'].mean()]
r2_stds  = [lr_cv['test_R2'].std(),  rf_cv['test_R2'].std()]
cols_ml  = ['#3498db','#27ae60']
bars_r2  = axes[0,0].bar(names_ml, r2_cvs, color=cols_ml, alpha=0.85,
                          edgecolor='white', width=0.4)
axes[0,0].errorbar(names_ml, r2_cvs, yerr=r2_stds, fmt='none',
                   color='black', capsize=5, lw=1.5)
for b,v in zip(bars_r2, r2_cvs):
    axes[0,0].text(b.get_x()+b.get_width()/2, b.get_height()+0.003,
                   f'{v:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[0,0].set_ylim(0.7, 0.87); axes[0,0].set_ylabel("R²")
axes[0,0].set_title("5-Fold CV — R² Karşılaştırması", fontweight='bold')
axes[0,0].grid(axis='y', alpha=0.3)

# RF fold detayı
folds = [f'Fold {i+1}' for i in range(5)]
fold_r2  = rf_cv['test_R2']
fold_mae = -rf_cv['test_MAE']
x_pos = np.arange(5); ax2t = axes[0,1].twinx()
axes[0,1].bar(x_pos-0.2, fold_r2, 0.35, color='#27ae60', alpha=0.8, label='R²')
ax2t.bar(x_pos+0.2, fold_mae, 0.35, color='#e74c3c', alpha=0.7, label='MAE (m)')
axes[0,1].axhline(fold_r2.mean(), color='#1a5e35', ls='--', lw=1.5)
axes[0,1].set_xticks(x_pos); axes[0,1].set_xticklabels(folds, fontsize=9)
axes[0,1].set_ylabel("R²", color='#27ae60')
ax2t.set_ylabel("MAE (m)", color='#e74c3c')
axes[0,1].set_title("Random Forest 5-Fold Detayı", fontweight='bold')
axes[0,1].legend(loc='upper left', fontsize=8)
ax2t.legend(loc='upper right', fontsize=8)

# Feature importance
fi_sorted = fi_df.sort_values('Importance')
axes[0,2].barh(fi_sorted['Feature'], fi_sorted['Importance'],
               color='#9b59b6', alpha=0.85, edgecolor='white')
axes[0,2].set_xlabel("Importance")
axes[0,2].set_title("Random Forest Feature Importance", fontweight='bold')
axes[0,2].grid(axis='x', alpha=0.3)

# Actual vs Predicted (LR)
axes[1,0].scatter(y_te, y_pred_lr, alpha=0.3, s=8, color='#3498db')
mv = max(y_te.max(), y_pred_lr.max())
axes[1,0].plot([0,mv],[0,mv],'r--',lw=2)
axes[1,0].set_xlabel("Gerçek (m)"); axes[1,0].set_ylabel("Tahmin (m)")
axes[1,0].set_title(f"Linear Regression\nR²={r2_score(y_te,y_pred_lr):.4f}  "
                     f"MAE={mean_absolute_error(y_te,y_pred_lr):.1f}m", fontweight='bold')
axes[1,0].grid(True, alpha=0.3)

# Actual vs Predicted (RF)
axes[1,1].scatter(y_te, y_pred_rf, alpha=0.3, s=8, color='#27ae60')
mv2 = max(y_te.max(), y_pred_rf.max())
axes[1,1].plot([0,mv2],[0,mv2],'r--',lw=2)
axes[1,1].set_xlabel("Gerçek (m)"); axes[1,1].set_ylabel("Tahmin (m)")
axes[1,1].set_title(f"Random Forest\nR²={r2_score(y_te,y_pred_rf):.4f}  "
                     f"MAE={mean_absolute_error(y_te,y_pred_rf):.1f}m", fontweight='bold')
axes[1,1].grid(True, alpha=0.3)

# Residual
residuals = y_te.values - y_pred_rf
axes[1,2].hist(residuals, bins=40, color='#3498db', alpha=0.8, edgecolor='white')
axes[1,2].axvline(0, color='red', lw=2, ls='--')
axes[1,2].axvline(residuals.mean(), color='orange', lw=1.5, ls='--',
                  label=f'Ort. hata={residuals.mean():.1f}m')
axes[1,2].set_xlabel("Artık (m)"); axes[1,2].set_ylabel("Frekans")
axes[1,2].set_title("Residual Dağılımı (Random Forest)", fontweight='bold')
axes[1,2].legend(fontsize=9); axes[1,2].grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/faz7_ml.png', dpi=120, bbox_inches='tight')
plt.close()
print("  [✓] outputs/faz7_ml.png")


# ════════════════════════════════════════════════════════════════
# FAZ 8 — STORAGE POLICY KARŞILAŞTIRMASI
# ════════════════════════════════════════════════════════════════
print("\n" + "─"*65)
print("  FAZ 8: STORAGE POLICY KARŞILAŞTIRMASI")
print("─"*65)
print("""
  4 depolama stratejisi karşılaştırılıyor:
  ● Class-Based   ● Dedicated   ● Hybrid   ● Random
  Her strateji için:
    - Greedy (En Yakın Komşu) mesafesi
    - Apriori+ABC optimize mesafesi
  Sonuç: mevcut durum dahil 5 strateji × 2 yöntem
""")

def get_policy_wave_lc(storage_df, policy_name):
    """Storage policy'den wave bazlı LC listesi çıkar."""
    id_cols = ['Location']
    if 'ABCCOD' in storage_df.columns:   id_cols.append('ABCCOD')
    elif 'XYZCOD' in storage_df.columns: id_cols.append('XYZCOD')
    storage_df = storage_df.copy()
    storage_df.columns = storage_df.columns.astype(str).str.strip()
    sl = storage_df.melt(id_vars=id_cols, var_name='slot', value_name='product_info')
    sl = sl.dropna(subset=['product_info'])
    sl[['reference','size']] = sl['product_info'].str.split(';', expand=True)
    sl['size'] = pd.to_numeric(sl['size'], errors='coerce')
    sl = sl.dropna(subset=['size'])
    mapping = (sl[['reference','size','Location']]
               .drop_duplicates(subset=['reference','size'])
               .rename(columns={'Location': f'{policy_name}_loc'}))
    sc = step4.merge(mapping,
        left_on=['reference','Size (US)'],
        right_on=['reference','size'], how='left')
    sc[f'{policy_name}_loc'] = sc[f'{policy_name}_loc'].astype(str).str.strip()
    st = df_storage.copy()
    st['originalLocation'] = st['originalLocation'].str.strip()
    sc = sc.merge(st, left_on=f'{policy_name}_loc',
                  right_on='originalLocation', how='left',
                  suffixes=('', f'_{policy_name}'))
    xc = f'x_{policy_name}' if f'x_{policy_name}' in sc.columns else 'x'
    yc = f'y_{policy_name}' if f'y_{policy_name}' in sc.columns else 'y'
    sc2 = sc.dropna(subset=[xc, yc]).copy()

    def fl(row):
        d = np.sqrt((df_nav['x_nav']-row[xc])**2 + (df_nav['y_nav']-row[yc])**2)
        return df_nav.loc[d.idxmin(), 'labels']

    sc2[f'lc_{policy_name}'] = sc2.apply(fl, axis=1)
    return sc2.groupby('waveNumber')[f'lc_{policy_name}'].apply(
        lambda l: remove_dups(list(l)))

N_SAMPLE_POLICY = 200

print(f"  Her policy için {N_SAMPLE_POLICY} wave test ediliyor...")
rnd_s2 = df_rnd_s.copy()
if 'originalLocation' in rnd_s2.columns:
    rnd_s2 = rnd_s2.rename(columns={'originalLocation':'Location'})

policy_lc = {
    'current':   wave_lc,
    'class':     get_policy_wave_lc(df_class_s, 'class'),
    'dedicated': get_policy_wave_lc(df_ded_s,   'dedicated'),
    'hybrid':    get_policy_wave_lc(df_hyb_s,   'hybrid'),
    'random':    get_policy_wave_lc(rnd_s2,      'random'),
}

common_waves = set(policy_lc['current'].index)
for lc_s in policy_lc.values():
    common_waves &= set(lc_s.index)

sample_w = sorted(list(common_waves))[:N_SAMPLE_POLICY]
print(f"  Ortak wave: {len(common_waves):,}  |  Test: {len(sample_w)}")

policy_rows = []
for wid in sample_w:
    row = {'waveNumber': wid}
    for name, lc_series in policy_lc.items():
        lc = lc_series.get(wid, [])
        if not lc:
            row[f'{name}_greedy'] = np.nan
            row[f'{name}_abc']    = np.nan
            continue
        gr = greedy_lc_route(lc, lc_coords)
        gd = calc_dist_lc(gr, lc_coords)
        if len(set(lc)) >= 2:
            ad, _, _ = abc_optimize_lc(lc, lc_coords,
                                       colony_size=OPTIMAL_COLONY,
                                       max_cycles=OPTIMAL_CYCLES,
                                       limit_mult=OPTIMAL_LIMIT,
                                       guided_seed=lc)
        else:
            ad = gd
        row[f'{name}_greedy'] = gd
        row[f'{name}_abc']    = ad
    policy_rows.append(row)

policy_df = pd.DataFrame(policy_rows).dropna()

policy_names  = ['current','class','dedicated','hybrid','random']
policy_labels = ['Mevcut\n(Current)','Class-Based\nStorage',
                 'Dedicated\nStorage','Hybrid\nStorage','Random\nStorage']

print(f"\n── Storage Policy + Apriori+ABC Sonuçları ──")
print(f"  {'Strateji':<22} {'Greedy':>10} {'Apriori+ABC':>13} {'Kazanım%':>10}")
print(f"  {'─'*58}")
policy_summary = []
for name, lbl in zip(policy_names, policy_labels):
    gc = f'{name}_greedy'; ac = f'{name}_abc'
    if gc not in policy_df.columns: continue
    g = policy_df[gc].mean(); a = policy_df[ac].mean()
    imp = (g-a)/g*100
    policy_summary.append({'label':lbl.replace('\n',' '), 'greedy':g, 'abc':a, 'imp':imp})
    print(f"  {lbl.replace(chr(10),' '):<22} {g:>10.1f} {a:>13.1f} {imp:>9.1f}%")

policy_summary_df = sorted(policy_summary, key=lambda x: x['abc'])

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Faz 8 — Storage Policy Karşılaştırması\n"
             "Greedy vs Apriori+ABC (Özgün Algoritma)",
             fontsize=13, fontweight='bold')

colors_p = ['#95a5a6','#3498db','#9b59b6','#e67e22','#e74c3c']
g_means  = [policy_df[f'{p}_greedy'].mean() for p in policy_names
            if f'{p}_greedy' in policy_df.columns]
a_means  = [policy_df[f'{p}_abc'].mean()    for p in policy_names
            if f'{p}_abc'    in policy_df.columns]
imp_list = [(g-a)/g*100 for g,a in zip(g_means, a_means)]
lbl_short = ['Current','Class','Dedicated','Hybrid','Random']

# 8a. Bar yan yana
x = np.arange(len(lbl_short)); w = 0.35
axes[0,0].bar(x-w/2, g_means, w, color=colors_p, alpha=0.75,
              edgecolor='white', label='Greedy')
axes[0,0].bar(x+w/2, a_means, w, color=[c+'88' for c in ['#7f8c8d','#1a6fa8',
              '#6c3483','#a04000','#a93226']], alpha=0.95,
              edgecolor='white', label='Apriori+ABC')
for i,(g,a) in enumerate(zip(g_means,a_means)):
    axes[0,0].text(x[i]-w/2, g+15, f'{g:.0f}', ha='center', fontsize=7, fontweight='bold')
    axes[0,0].text(x[i]+w/2, a+15, f'{a:.0f}', ha='center', fontsize=7,
                   fontweight='bold', color='navy')
axes[0,0].set_xticks(x); axes[0,0].set_xticklabels(lbl_short, fontsize=9)
axes[0,0].set_ylabel("Ort. Rota Mesafesi (m)")
axes[0,0].set_title("Greedy vs Apriori+ABC\n(Her Strateji)", fontweight='bold')
axes[0,0].legend(fontsize=9); axes[0,0].grid(axis='y', alpha=0.3)

# 8b. Kazanım %
bars = axes[0,1].bar(lbl_short, imp_list, color=colors_p, alpha=0.85,
                     edgecolor='white', width=0.55)
for b,v in zip(bars, imp_list):
    axes[0,1].text(b.get_x()+b.get_width()/2, b.get_height()+0.2,
                   f'%{v:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[0,1].axhline(np.mean(imp_list), color='red', ls='--', lw=1.5,
                  label=f'Ort. %{np.mean(imp_list):.1f}')
axes[0,1].set_ylabel("ABC Kazanımı (%)")
axes[0,1].set_title("Apriori+ABC Kazanımı\n(Her Strateji)", fontweight='bold')
axes[0,1].legend(fontsize=9); axes[0,1].grid(axis='y', alpha=0.3)

# 8c. ABC mesafeleri — mevcut greedy'ye normalize
cur_g = policy_df['current_greedy'].mean()
norm_vals = [a/cur_g*100 for a in a_means]
bar_c_norm = ['#27ae60' if v<100 else '#e74c3c' for v in norm_vals]
axes[0,2].bar(lbl_short, norm_vals, color=bar_c_norm, alpha=0.85,
              edgecolor='white', width=0.55)
axes[0,2].axhline(100, color='black', ls='--', lw=2,
                  label=f'Mevcut Greedy={cur_g:.0f}m')
for i,(b,n,a) in enumerate(zip(axes[0,2].patches, norm_vals, a_means)):
    axes[0,2].text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                   f'{a:.0f}m\n({n:.1f}%)', ha='center', fontsize=8, fontweight='bold')
axes[0,2].set_ylabel("Mevcut Greedy'ye Göre (%)")
axes[0,2].set_title("ABC-Optimize Mesafeler\n(Mevcut Greedy = 100%)", fontweight='bold')
axes[0,2].legend(fontsize=9); axes[0,2].grid(axis='y', alpha=0.3)

# 8d. Scatter — Greedy vs ABC
for p, col in zip(policy_names, colors_p):
    gc = f'{p}_greedy'; ac = f'{p}_abc'
    if gc not in policy_df.columns: continue
    axes[1,0].scatter(policy_df[gc], policy_df[ac], alpha=0.4, s=12,
                      color=col, label=p.capitalize())
mv_all = max(policy_df[[f'{p}_greedy' for p in policy_names
                         if f'{p}_greedy' in policy_df.columns]].max().max(),
             policy_df[[f'{p}_abc'    for p in policy_names
                         if f'{p}_abc'    in policy_df.columns]].max().max())
axes[1,0].plot([0,mv_all],[0,mv_all],'k--',lw=1.5, label='y=x (eşit)')
axes[1,0].set_xlabel("Greedy (m)"); axes[1,0].set_ylabel("Apriori+ABC (m)")
axes[1,0].set_title("Greedy vs Apriori+ABC\n(Tüm Stratejiler)", fontweight='bold')
axes[1,0].legend(fontsize=7, markerscale=2); axes[1,0].grid(True, alpha=0.3)

# 8e. Box plot
plot_data_p = [policy_df[f'{p}_abc'] for p in policy_names
               if f'{p}_abc' in policy_df.columns]
bp2 = axes[1,1].boxplot(plot_data_p, labels=lbl_short, patch_artist=True,
                         medianprops=dict(color='black', lw=2))
for patch, color in zip(bp2['boxes'], colors_p):
    patch.set_facecolor(color); patch.set_alpha(0.7)
axes[1,1].set_ylabel("Apriori+ABC Rota Mesafesi (m)")
axes[1,1].set_title("Apriori+ABC Dağılımı\n(Her Storage Stratejisi)", fontweight='bold')
axes[1,1].grid(axis='y', alpha=0.3)

# 8f. Özet tablo
axes[1,2].axis('off')
col_labels = ['Strateji','Greedy (m)','Apriori+ABC (m)','Kazanım %','Rank']
rows_tbl = []
for rank, ps in enumerate(policy_summary_df, 1):
    rows_tbl.append([ps['label'], f"{ps['greedy']:.1f}",
                     f"{ps['abc']:.1f}", f"%{ps['imp']:.1f}", f"#{rank}"])
tbl = axes[1,2].table(cellText=rows_tbl, colLabels=col_labels,
                       cellLoc='center', loc='center',
                       bbox=[0, 0.1, 1, 0.85])
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5)
tbl.auto_set_column_width(list(range(len(col_labels))))
for j in range(len(col_labels)):
    tbl[0,j].set_facecolor('#2c3e50')
    tbl[0,j].set_text_props(color='white', fontweight='bold')
for j in range(len(col_labels)):
    tbl[1,j].set_facecolor('#d5f5e3')
axes[1,2].set_title("Sonuç Özeti — ABC Mesafesine Göre Sıralı",
                     fontweight='bold', pad=12)

plt.tight_layout()
plt.savefig('outputs/faz8_storage_policy.png', dpi=120, bbox_inches='tight')
plt.close()
print("  [✓] outputs/faz8_storage_policy.png")


# ════════════════════════════════════════════════════════════════
# PROJE ÖZET
# ════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  PROJE TAMAMLANDI — ÖZET SONUÇLAR")
print("="*65)
print(f"""
  FAZ 1 — EDA:
    Veri          : {len(df_orders):,} sipariş satırı | {df_orders['orderNumber'].nunique():,} sipariş
    Tarih aralığı : {df_orders['creationDate'].min().date()} → {df_orders['creationDate'].max().date()}
    En yoğun saat : {dfOP.groupby('Hour')['quantity (units)'].sum().idxmax()}:00

  FAZ 2 — Feature Engineering:
    df_model      : {df_model.shape[0]:,} wave × {df_model.shape[1]} özellik
    Dalga yoğunluğu ort: {df_model['Dalga_Yogunlugu'].mean():.2f}

  FAZ 3 — ABC Analizi:
    A={n_A} ürün (%79.9) → IO yakını | B={n_B} | C={n_C}
    Stok yerleşim kazanımı: ↓%{abc_improve:.1f}
    Makale ABCCOD uyum oranı: %{match_rate:.1f}

  FAZ 4 — Apriori:
    Birliktelik kuralı : {len(rules):,} (Lift≥{STRONG_LIFT}: {len(strong_rules):,})
    En güçlü lift      : {rules.iloc[0]['lift']:.2f}

  FAZ 5 — Apriori+ABC (Özgün):
    ABC vs Greedy iyileşme : %{df_model['improvement_pct'].mean():.2f} (ort.)
    ABC > Greedy olan wave : {(df_model['abc_optimized']<df_model['greedy_distance']).sum():,}/{len(df_model):,}

  FAZ 6 — Hiperparametre (Grid Search + ABC-HP):
    Optimal: colony={OPTIMAL_COLONY}, limit={OPTIMAL_LIMIT}, cycles={OPTIMAL_CYCLES}

  FAZ 7 — ML Modeli (abc_optimized hedef):
    Random Forest R² : {rf_cv['test_R2'].mean():.4f}
    Random Forest MAE: {-rf_cv['test_MAE'].mean():.1f} m
    En önemli feature: {fi_df.iloc[0]['Feature']}

  FAZ 8 — Storage Policy ({N_SAMPLE_POLICY} wave):
    En iyi ABC mesafesi : {policy_summary_df[0]['label']} ({policy_summary_df[0]['abc']:.1f}m)
    En büyük kazanım    : {max(policy_summary_df, key=lambda x: x['imp'])['label']}
                          (%{max(policy_summary_df, key=lambda x: x['imp'])['imp']:.1f})

  Çıktı Dosyaları:
    outputs/faz1_eda.png
    outputs/faz2_features.png
    outputs/faz3_abc.png
    outputs/faz4_apriori.png
    outputs/faz5_apriori_abc.png
    outputs/faz6_hyperparameter.png
    outputs/faz7_ml.png
    outputs/faz8_storage_policy.png
    outputs/association_rules.csv
    outputs/proximity_pairs.csv
    outputs/optimal_params.json
""")
print("="*65)