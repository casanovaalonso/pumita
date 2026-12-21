"""Original Spanish diagnostic prompts for local development."""

_FORMAT = (
    ("Escribe lunes en mayúsculas.", "LUNES"),
    ("Escribe CASA en minúsculas.", "casa"),
    ("Escribe el número 7 con tres dígitos, rellenando con ceros a la izquierda.", "007"),
    ("Une pan y sal con un guion simple, en ese orden.", "pan-sal"),
    ("Encierra eco entre corchetes.", "[eco]"),
    ("Escribe el código Sol con el prefijo ID: y sin espacios.", "ID:Sol"),
    ("Separa azul y verde con una coma, en ese orden y sin espacios.", "azul,verde"),
    ("Escribe el símbolo de apertura de interrogación en español.", "¿"),
    ("Escribe el ordinal abreviado masculino de tercero, con punto.", "3.º"),
    ("Escribe 5 de marzo de 2024 en el formato AAAA-MM-DD.", "2024-03-05"),
    ("Escribe las letras n, a y r en orden inverso y sin separador.", "ran"),
    ("Abrevia Norte Este con sus iniciales mayúsculas sin puntos.", "NE"),
    ("Escribe el literal Ñ seguido de dos signos de suma.", "Ñ++"),
    ("Escribe 2 euros con el símbolo a la derecha y sin espacios.", "2€"),
    ("Escribe rojo dos veces con una barra diagonal entre ambas palabras.", "rojo/rojo"),
)

_EXTRACTION = (
    ("En «lugar: pinar; clave: Q-03», copia el valor de clave.", "Q-03"),
    ("De la lista cobre, estaño, plata, copia el segundo elemento.", "estaño"),
    ("En «Iria recibió el paquete de Saúl», extrae el nombre de quien lo recibió.", "Iria"),
    ("En el intervalo «lunes a jueves», escribe el día final.", "jueves"),
    ("Del identificador «nido#R41», copia lo que sigue a #.", "R41"),
    ("De «antes [M9] después», copia el contenido de los corchetes.", "M9"),
    ("En «Ana: 4; Leo: 7; Ada: 9», extrae el número asociado a Leo.", "7"),
    ("En «saldo pendiente: 0062 euros», copia todos los dígitos del saldo.", "0062"),
    ("En «turno A cancelado; turno B vigente», extrae la letra del turno vigente.", "B"),
    ("De «Bruna salió a las 08:15 y volvió a las 09:00», copia la hora de salida.", "08:15"),
    ("Del texto «talla=M; color=gris», extrae el valor de color.", "gris"),
    ("En «El tren parte de Loma y termina en Faro», extrae el destino.", "Faro"),
    ("En «Mateo escogió pera, uva y ciruela», copia la última fruta.", "ciruela"),
    ("De «cuaderno (papel reciclado)», extrae las palabras dentro del paréntesis.", "papel reciclado"),
    ("En «Rosa tiene 2 gatos y 1 perro», extrae el número de perros.", "1"),
)

_CALCULATION = (
    ("Calcula 8 + 9.", 8 + 9),
    ("Hay 19 fichas en una bolsa y 7 en otra. ¿Cuántas hay en total?", 19 + 7),
    ("Calcula 14 + 8.", 14 + 8),
    ("Si tenías 29 sellos y regalaste 8, ¿cuántos te quedan?", 29 - 8),
    ("Calcula 40 - 7.", 40 - 7),
    ("Un estante tenía 18 libros y retiraron 13. ¿Cuántos quedaron?", 18 - 13),
    ("Calcula 16 + 7.", 16 + 7),
    ("Junta tres grupos de 8 monedas. ¿Cuántas monedas hay?", 3 * 8),
    ("Calcula 12 × 7.", 12 * 7),
    ("Calcula 11 × 9.", 11 * 9),
    ("Hay 8 cajas de 12 hojas. ¿Cuántas hojas hay?", 8 * 12),
    ("Calcula 12 × 11.", 12 * 11),
    ("Una cuadrícula tiene 9 filas de 8 celdas. ¿Cuántas celdas tiene?", 9 * 8),
    ("Calcula 9 × 9.", 9 * 9),
    ("Calcula 7 × 8.", 7 * 8),
    ("En cada uno de 6 estantes caben 15 vasos. ¿Cuántos caben en total?", 6 * 15),
    ("Reparte 96 fichas en 8 montones iguales. ¿Cuántas lleva cada montón?", 96 // 8),
    ("Calcula 98 dividido entre 7.", 98 // 7),
    ("Si 55 cartas se reparten entre 5 personas por igual, ¿cuántas recibe cada una?", 55 // 5),
    ("Calcula 156 dividido entre 12.", 156 // 12),
)


def spanish_manifest():
    """Return a fresh manifest with stable IDs and original development cases."""
    groups = (("fmt", _FORMAT), ("extract", _EXTRACTION), ("calc", _CALCULATION))
    rows = [
        {
            "domain": "local_es",
            "id": f"es-{group}-{index:02d}",
            "question": f"{question} Devuelve solo la respuesta.",
            "answer": str(answer),
        }
        for group, cases in groups
        for index, (question, answer) in enumerate(cases, start=1)
    ]
    return {"split": "dev", "rows": rows}


def score_spanish(response, reference):
    """Compare exact text after stripping surrounding whitespace."""
    return response.strip() == reference.strip()
