"""Functii de intrare/iesire pentru instanta TSP si rezultate."""


def citeste_matrice(cale_fisier):
    """Citeste si valideaza o matrice TSP simetrica din fisier text.

    Format asteptat:
        linia 1: N
        urmatoarele N linii: N intregi separate prin spatii

    Args:
        cale_fisier: Calea catre fisierul de intrare.

    Returns:
        Un tuplu (n, matrice), unde n este numarul de orase, iar matrice este
        lista de liste cu distantele dintre orase.

    Raises:
        FileNotFoundError: Daca fisierul nu exista.
        ValueError: Daca fisierul are format invalid sau matricea nu respecta
            conditiile TSP simetric (diagonala 0 si simetrie).
    """
    with open(cale_fisier, "r", encoding="utf-8") as fisier:
        linii = [linie.strip() for linie in fisier if linie.strip()]

    if not linii:
        raise ValueError("Fisierul de intrare este gol.")

    try:
        n = int(linii[0])
    except ValueError as exc:
        raise ValueError("Prima linie trebuie sa contina un numar intreg N.") from exc

    if n < 2:
        raise ValueError("N trebuie sa fie cel putin 2.")

    if len(linii) != n + 1:
        raise ValueError(
            f"Numar invalid de linii. Asteptat {n + 1}, primit {len(linii)}."
        )

    matrice = []
    for index in range(1, n + 1):
        valori = linii[index].split()
        if len(valori) != n:
            raise ValueError(
                f"Linia {index + 1} trebuie sa contina {n} valori, "
                f"nu {len(valori)}."
            )
        try:
            rand = [int(val) for val in valori]
        except ValueError as exc:
            raise ValueError(
                f"Linia {index + 1} contine valori neintregi."
            ) from exc
        matrice.append(rand)

    for i in range(n):
        if matrice[i][i] != 0:
            raise ValueError(f"Diagonala trebuie sa fie 0. Eroare la [{i}][{i}].")
        for j in range(i + 1, n):
            if matrice[i][j] <= 0 or matrice[j][i] <= 0:
                raise ValueError("Distantele intre orase diferite trebuie sa fie > 0.")
            if matrice[i][j] != matrice[j][i]:
                raise ValueError(
                    f"Matricea trebuie sa fie simetrica. "
                    f"Eroare la [{i}][{j}] si [{j}][{i}]."
                )

    return n, matrice


def salveaza_rezultat(cale_fisier, traseu, cost_minim, durata):
    """Salveaza rezultatul TSP intr-un fisier text.

    Args:
        cale_fisier: Calea fisierului de iesire.
        traseu: Traseul optim fara revenirea finala la start.
        cost_minim: Costul minim al turului gasit.
        durata: Timpul de executie in secunde.

    Returns:
        None.

    Raises:
        OSError: Daca fisierul nu poate fi scris.
    """
    if traseu:
        traseu_text = " -> ".join(map(str, traseu)) + f" -> {traseu[0]}"
    else:
        traseu_text = "N/A"

    continut = [
        f"Traseu optim: {traseu_text}",
        f"Cost minim: {cost_minim}",
        f"Timp de executie: {durata:.6f} secunde",
    ]

    with open(cale_fisier, "w", encoding="utf-8") as fisier:
        fisier.write("\n".join(continut) + "\n")