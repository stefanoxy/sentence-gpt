"""
Formattazione di valori in testo.
"""


def format_seed(seed: int) -> str:
    """Seed in esadecimale con prefisso 0x e 8 cifre, usato in log, tabelle, grafici e nomi dei checkpoint.
    Ad esempio 51966 -> 0x0000cafe."""
    return f"0x{seed:08x}"


def format_duration(seconds: float) -> str:
    """Formato leggibile per i tempi stampati dagli script.
    Le unita' piu' grandi compaiono solo se non sono zero, ad esempio 83 -> '1m 23s', 3725 -> '1h 02m 05s', 45 -> '45s'."""
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"
