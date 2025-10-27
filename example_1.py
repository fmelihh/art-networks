import numpy as np


def art(input_size: int = 3, num_categories: int = 3, p: float = 0.5):
    # Ai matrix
    B = np.full((num_categories, input_size), 1 / (1 + input_size))

    # Ag matrix
    T = np.ones((num_categories, input_size))

    print(f"Bottom Up: {B}")
    print(f"Top Down: {T}")

    input_patterns = [
        np.array([1, 0, 1]),
        np.array([1, 1, 0]),
        np.array([0, 0, 1]),
    ]

    category_assignments = {}

    for i, I in enumerate(input_patterns):
        # activation değerlerini bul (dot product ile)
        activations = B.dot(I)
        print(f" Row {i}, Activations: {activations}")

        # Kazanan değerleri seç
        winner_indices = np.argsort(activations)[::-1]
        print(f" Row {i}, Winners: {winner_indices}")

        resonance_found = False
        for j_winner in winner_indices:
            # Uygunluk Testi (benzerlik oranı s1/s2)
            s1 = np.sum(I)
            match_vector = T[j_winner].dot(I)
            s2 = np.sum(match_vector)

            if s2 == 0:
                test_ratio = 1.0
            else:
                test_ratio = s2 / s1

            # eğer benzerlik oranı p oranından büyük veya eşitse
            if test_ratio >= p:
                print(f"Başarılı! Kategori {j_winner} seçildi.")
                resonance_found = True

                T[j_winner] = T[j_winner].dot(I)
                B[j_winner] = T[j_winner] / (0.5 + s2)

                category_assignments[i] = j_winner

                break

        if not resonance_found:
            category_assignments[i] = -1


if __name__ == "__main__":
    art()
