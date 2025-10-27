import numpy as np

input_size = 3

p = 0.5

num_categories = 5

# num_categories -> row
# input_size -> column
# TOP DOWN
T = np.ones((num_categories, input_size))

# Bottom Up
B = np.full((num_categories, input_size), 1 / (1 + input_size))

input_patterns = [
    np.array([1, 0, 0]),  # Desen A
    np.array([0, 0, 1]),  # Desen B (Desen A'dan çok farklı)
    np.array([1, 1, 0]),  # Desen C (Desen A'ya benziyor)
    np.array([0, 1, 1]),  # Desen D (Desen B'ye benziyor)
    np.array([1, 0, 1]),  # Desen E (Hem A hem B'den parçalar taşıyor)
]

category_assignments = {}

for i, I in enumerate(input_patterns):
    activations = B.dot(I)
    winner_indices = np.argsort(activations)[::-1]

    resonance_found = False
    for j_winner in winner_indices:
        print(
            f"  -> Aday Kategori: {j_winner} (Aktivasyon: {activations[j_winner]:.2f})"
        )

        prototype_T = T[j_winner]
        match_vector = np.logical_and(prototype_T, I)

        match_degree = np.sum(match_vector)
        input_magnitude = np.sum(I)

        if input_magnitude == 0:
            test_ratio = 1.0
        else:
            test_ratio = match_degree / input_magnitude

        print(
            f"    Vigilans Testi: (Eşleşme {match_degree} / Girdi {input_magnitude}) = {test_ratio:.2f}"
        )

        if test_ratio >= p:
            print(f"Başarılı! Kategori {j_winner} seçildi.")
            resonance_found = True

            T[j_winner] = np.logical_and(prototype_T, I)
            T_j_magnitude = np.sum(T[j_winner])
            B[j_winner] = T[j_winner] / (0.5 + T_j_magnitude)

            category_assignments[i] = j_winner

            break

        else:
            print(f"Başarısız. Kategori {j_winner} resetlendi (çok farklı).")

    if not resonance_found:
        print(f"  Uyarı: Desen {I} için atanacak uygun kategori bulunamadı.")
        category_assignments[i] = -1


# 5. SONUÇLAR
# -------------------------------------------------
print("\n\n--- ÖĞRENME TAMAMLANDI ---")
print("Nihai Atamalar (Desen İndeksi -> Kategori İndeksi):")
print(category_assignments)

print("\nNihai T Ağırlıkları (Öğrenilen Prototip Kategorileri):")
print(T)

print("\nNihai B Ağırlıkları (Güncellenmiş Seçim Ağırlıkları):")
print(B.round(2))  # Daha okunaklı olması için yuvarlandı
