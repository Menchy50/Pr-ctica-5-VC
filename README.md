# Visión por computador con la cara: Espejo de Emociones y Juego de Conducción

Este proyecto tiene dos programas en Python que usan la webcam y OpenCV para reaccionar a la cara del usuario en tiempo real:

| Programa | Archivo | Qué hace |
|---|---|---|
| Espejo de Emociones | `Prototipo1` | Detecta la emoción con un modelo SVM propio con el dataset FER-2013 y muestra un efecto visual distinto para cada emoción. |
| Juego de Conducción Facial | `Prototipo2` | Un coche esquiva piedras. Se conduce inclinando la cabeza y se activa un turbo cerrando los ojos. |

---

## Partes comunes a los dos programas

### Detección de caras con Viola-Jones (Haar Cascades)

Los dos programas usan los clasificadores Haar que vienen con OpenCV. Si hay varias caras, se queda con **la más grande** (la de mayor área), que suele ser la del usuario.

```python
detector_caras = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

caras = detector_caras.detectMultiScale(imagen_gris, 1.1, 5, minSize=(80, 80))
cara = max(caras, key=lambda c: c[2] * c[3])   # c = (x, y, ancho, alto)
```

### Efecto espejo

La imagen se voltea horizontalmente para que el usuario se vea como en un espejo. Así, inclinar la cabeza o moverse a un lado se corresponde con lo que se ve en pantalla.

```python
imagen = cv2.flip(imagen, 1)
```

---

## 1. Espejo de Emociones

### Funcionamiento general

1. Cada 3 fotogramas se detecta la cara y se predice la emoción con el modelo SVM.
2. Si la emoción ha cambiado, se borran todos los efectos de la anterior.
3. Se crean los efectos de la emoción actual.
4. Se mueven y dibujan las pelotas, las gotas de lluvia y las partículas.
5. Se dibuja el recuadro de la cara y el nombre de la emoción.

| Emoción | Efecto |
|---|---|
| `happy` | Caen pelotas de playa del cielo. |
| `sad` | La imagen se tiñe de azul oscuro, aparecen nubes arriba y llueve. |
| `angry` | La imagen se tiñe de rojo, sale fuego de los ojos y humo de las orejas. |
| `neutral` | No sale nada. |

### Carga del modelo propio

El modelo se entrenó por separado y se guardó con `joblib`. Contiene el **SVM** y el **normalizador** (`MinMaxScaler`) que se usó en el entrenamiento. Hay que aplicar ese mismo normalizador a las características nuevas.

```python
datos_modelo = joblib.load("modelo_emociones_svm.pkl")
modelo_svm = datos_modelo['modelo']
normalizador = datos_modelo['scaler']

# Nombre de cada clase del modelo, en el mismo orden que en el entrenamiento (FER-2013)
EMOCIONES = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
```

> **Importante:** el SVM devuelve un número (0–6). La lista `EMOCIONES` traduce ese número a un nombre, así que su orden tiene que coincidir **exactamente** con el orden de las clases del entrenamiento. Si no coincide, las emociones salen cambiadas.

### Predicción de la emoción (HOG + SVM)

La cara se procesa igual que las imágenes de entrenamiento:

1. Se recorta y se redimensiona a **48×48** píxeles, el tamaño de FER-2013.
2. Se extraen las características **HOG** (histogramas de orientaciones del gradiente) **con los mismos parámetros del entrenamiento**: 8 orientaciones y celdas de 8×8, es decir, una rejilla de 6×6 celdas, lo que da 288 características.
3. Se normalizan y se pasan al SVM.

```python
def predecir_emocion(imagen_gris, cara_x, cara_y, cara_ancho, cara_alto):
    recorte_cara = cv2.resize(imagen_gris[cara_y:cara_y + cara_alto, cara_x:cara_x + cara_ancho], (48, 48))
    caracteristicas_hog = hog(recorte_cara, orientations=8, pixels_per_cell=(8, 8),
                              cells_per_block=(1, 1), block_norm='L1')
    clase_predicha = modelo_svm.predict(normalizador.transform([caracteristicas_hog]))[0]
    return EMOCIONES[int(clase_predicha)]
```

La predicción se hace **cada 3 fotogramas** para que el vídeo vaya fluido:

```python
if num_fotograma % 3 == 0:
    caras_detectadas = detector_caras.detectMultiScale(imagen_gris, 1.1, 5, minSize=(80, 80))
    if len(caras_detectadas) > 0:
        cara = max(caras_detectadas, key=lambda c: c[2] * c[3])
        emocion_actual = predecir_emocion(imagen_gris, *cara)
    else:
        cara = None
```

### Borrar los efectos al cambiar de emoción

Así no se mezclan los efectos de dos emociones distintas: por ejemplo, ya no caen pelotas cuando el usuario pasa de contento a triste.

```python
if emocion_actual != emocion_anterior:
    pelotas.clear()
    gotas_lluvia.clear()
    particulas.clear()
    emocion_anterior = emocion_actual
```

### Sistema de partículas

Todos los efectos se construyen con la misma idea: una **lista de diccionarios**, uno por cada elemento en pantalla. En cada fotograma se actualiza su posición, se dibuja y se borra cuando ya no hace falta. Hay tres listas:

```python
pelotas = []        # contento: {'x', 'y', 'velocidad'}
gotas_lluvia = []   # triste:   {'x', 'y', 'velocidad'}
particulas = []     # enfadado (fuego y humo): {'x', 'y', 'vel_x', 'vel_y', 'vida', 'color', 'radio', 'crecimiento'}
```

El fuego y el humo comparten la misma función y el mismo código de movimiento. Solo se diferencian en el **crecimiento**: el fuego se encoge (valor negativo) y el humo se agranda (valor positivo).

```python
def crear_particula(x, y, vel_x, vel_y, vida, color, radio, crecimiento):
    particulas.append({'x': x, 'y': y, 'vel_x': vel_x, 'vel_y': vel_y, 'vida': vida,
                       'color': color, 'radio': radio, 'crecimiento': crecimiento})

for particula in particulas[:]:
    particula['x'] += particula['vel_x']
    particula['y'] += particula['vel_y']
    particula['vida'] -= 1
    particula['radio'] += particula['crecimiento']
    if particula['vida'] <= 0 or particula['radio'] < 1:
        particulas.remove(particula)
    else:
        centro = (int(particula['x']), int(particula['y']))
        cv2.circle(imagen, centro, int(particula['radio']), particula['color'], -1)
```

### Contento: pelotas que caen

Aparece una pelota nueva con un 40 % de probabilidad en cada fotograma, hasta un máximo de 8. Su velocidad aumenta con una **gravedad** simple y se dibujan como una pelota de playa de 6 gajos de colores.

```python
if len(pelotas) < 8 and random.random() < 0.1:
    pelotas.append({'x': random.randint(40, ancho_imagen - 40), 'y': -40, 'velocidad': 2})

for pelota in pelotas[:]:
    pelota['velocidad'] = min(9, pelota['velocidad'] + 0.3)
    pelota['y'] += pelota['velocidad']
    centro = (int(pelota['x']), int(pelota['y']))
    for num_gajo, color_gajo in enumerate(COLORES_PELOTA):
        cv2.ellipse(imagen, centro, (RADIO_PELOTA, RADIO_PELOTA), 0,
                    num_gajo * 60, num_gajo * 60 + 60, color_gajo, -1)
```

### Triste: filtro azul, nubes y lluvia

**Filtro de color.** Se mezcla la imagen con una capa de un solo color usando `addWeighted`. La misma función sirve para el tono azul de triste y el rojo de enfadado.

```python
def aplicar_filtro_color(imagen, color, intensidad):
    capa_color = np.full_like(imagen, color)
    return cv2.addWeighted(imagen, 1 - intensidad, capa_color, intensidad, 0)

imagen = aplicar_filtro_color(imagen, (90, 50, 30), 0.35)
```

**Lluvia.** Cada fotograma se crean 8 gotas debajo de las nubes, que caen rápido y se dibujan como pequeñas líneas inclinadas.

```python
for _ in range(8):
    gotas_lluvia.append({'x': random.randint(0, ancho_imagen), 'y': 70,
                         'velocidad': random.uniform(12, 18)})
```

**Nubes.** Cada nube son 5 círculos grises superpuestos. Se desplazan poco a poco con `num_fotograma`, y el operador módulo `%` hace que vuelvan a entrar por la izquierda. Se dibujan al final para que la lluvia parezca salir de detrás de ellas.

```python
def dibujar_nubes(imagen, num_fotograma):
    ancho_imagen = imagen.shape[1]
    for num_nube in range(4):
        centro_x = int((num_nube * ancho_imagen / 3 + num_fotograma * 1.5) % (ancho_imagen + 200)) - 100
        centro_y = 45 + (num_nube % 2) * 15
        for desp_x, desp_y, radio in [(-55, 10, 35), (0, -8, 48), (55, 10, 35), (-25, 22, 32), (25, 22, 32)]:
            cv2.circle(imagen, (centro_x + desp_x, centro_y + desp_y), radio, (95, 95, 95), -1)
```

### Enfadado: filtro rojo, fuego por los ojos y humo por las orejas

Los ojos y las orejas no se detectan: su posición se **estima en proporción al recuadro de la cara**. Los ojos están al 32 % y al 68 % del ancho, a un 42 % de la altura. Las orejas están en los bordes laterales, a media altura.

```python
imagen = aplicar_filtro_color(imagen, (0, 0, 220), 0.3)

altura_ojos = cara_y + int(cara_alto * 0.42)
for ojo_x in (cara_x + int(cara_ancho * 0.32), cara_x + int(cara_ancho * 0.68)):
    for _ in range(3):
        crear_particula(ojo_x, altura_ojos, random.uniform(-1.5, 1.5), random.uniform(-6, -2),
                        vida=20, color=random.choice(COLORES_FUEGO), radio=9, crecimiento=-0.5)

altura_orejas = cara_y + cara_alto // 2
for oreja_x, direccion in ((cara_x, -1), (cara_x + cara_ancho, 1)):
    for _ in range(2):
        tono_gris = random.randint(150, 210)
        crear_particula(oreja_x, altura_orejas, direccion * random.uniform(0.5, 2),
                        random.uniform(-3, -1.5), vida=30, color=(tono_gris,) * 3,
                        radio=6, crecimiento=0.6)
```

---

**Resultado:**

Esta en el video prototipo1.mp4

---

## 2. Juego de Conducción Facial

### Cómo se juega

- **Inclinar la cabeza** a la izquierda o a la derecha (más de 12°) cambia el coche de carril. Hay 5 carriles.
- Hay que **esquivar las piedras**. Si una toca el coche, se acaba la partida.
- La **barra de turbo** se carga sola (10 % por segundo). Cuando está llena, **cerrar los ojos** activa el turbo durante 5 segundos.
- Con el turbo todo va más rápido, se ganan el doble de puntos y las piedras **se rompen** al chocar, dando +500 puntos.

### Constantes de configuración

Todos los valores del juego están arriba con nombre, para poder ajustar la dificultad fácilmente:

```python
NUM_CARRILES = 5
ANGULO_PARA_GIRAR = 12          # grados que hay que inclinar la cabeza para cambiar de carril
PAUSA_ENTRE_GIROS = 0.55        # segundos mínimos entre dos cambios de carril
FOTOGRAMAS_OJOS_CERRADOS = 5    # fotogramas seguidos con los ojos cerrados para lanzar el turbo
DURACION_TURBO = 5              # segundos
VELOCIDAD_NORMAL = 85           # velocidad de las piedras (píxeles por segundo)
VELOCIDAD_TURBO = 220
```

### Detección de los ojos

Los ojos se buscan **solo en la mitad superior de la cara**. Así se evitan falsos positivos en la boca o la nariz, y la detección va más rápida. Se usa el clasificador `haarcascade_eye_tree_eyeglasses`, que funciona mejor con gafas. Los centros se ordenan por la coordenada X: el primero es el ojo izquierdo en pantalla y el último el derecho.

```python
zona_ojos = imagen_gris[cara_y:cara_y + int(cara_alto * 0.55), cara_x:cara_x + cara_ancho]
ojos = detector_ojos.detectMultiScale(zona_ojos, 1.1, 5, minSize=(18, 18))
centros_ojos = sorted((cara_x + ojo_x + ojo_ancho // 2, cara_y + ojo_y + ojo_alto // 2)
                      for ojo_x, ojo_y, ojo_ancho, ojo_alto in ojos)
```

### Girar inclinando la cabeza

Con los dos ojos detectados, la **inclinación de la cabeza** es el ángulo de la línea que los une, calculado con `atan2`. Si supera ±12°, el coche cambia de carril. Hay una pausa mínima entre giros para que no salte varios carriles de golpe.

```python
ojo_izquierdo, ojo_derecho = centros_ojos[0], centros_ojos[-1]
inclinacion = math.degrees(math.atan2(ojo_derecho[1] - ojo_izquierdo[1],
                                      ojo_derecho[0] - ojo_izquierdo[0]))

if ahora - ultimo_giro > PAUSA_ENTRE_GIROS:
    if inclinacion < -ANGULO_PARA_GIRAR and carril_coche > 0:
        carril_coche -= 1
        ultimo_giro = ahora
    elif inclinacion > ANGULO_PARA_GIRAR and carril_coche < NUM_CARRILES - 1:
        carril_coche += 1
        ultimo_giro = ahora
```

### Activar el turbo cerrando los ojos

Si se ve la cara pero **ningún ojo**, se considera que los ojos están cerrados. Para que un parpadeo no active el turbo por error, tiene que ocurrir durante varios fotogramas seguidos.

```python
elif len(centros_ojos) == 0:
    ojos_cerrados_seguidos += 1
else:
    ojos_cerrados_seguidos = 0

if carga_turbo >= 100 and not turbo_activo and ojos_cerrados_seguidos >= FOTOGRAMAS_OJOS_CERRADOS:
    turbo_activo = True
    fin_turbo = ahora + DURACION_TURBO
```

### Movimiento independiente de los FPS

Las velocidades están en **píxeles por segundo** y se multiplican por el tiempo real transcurrido entre fotogramas (`segundos_pasados`). Así el juego va a la misma velocidad aunque la cámara dé más o menos fotogramas por segundo.

```python
ahora = time.time()
segundos_pasados = ahora - tiempo_anterior
tiempo_anterior = ahora

piedra['y'] += velocidad_piedras * segundos_pasados
puntuacion += 100 * segundos_pasados
```

### Turbo: carga y descarga de la barra

```python
if turbo_activo:
    tiempo_restante = fin_turbo - ahora
    carga_turbo = max(0, tiempo_restante / DURACION_TURBO * 100)
    turbo_activo = tiempo_restante > 0
    puntuacion += 200 * segundos_pasados
else:
    carga_turbo = min(100, carga_turbo + 10 * segundos_pasados)
    puntuacion += 100 * segundos_pasados
```

### Piedras y colisiones

Las piedras aparecen arriba en un carril aleatorio y bajan. Una piedra choca con el coche si está **en el mismo carril** y a menos de 35 píxeles de altura. Hay tres casos posibles:

```python
for piedra in piedras[:]:
    piedra['y'] += velocidad_piedras * segundos_pasados
    choca_con_coche = piedra['carril'] == carril_coche and abs(piedra['y'] - coche_y) < 35

    if choca_con_coche and turbo_activo:
        puntuacion += 500
        piedras.remove(piedra)
    elif choca_con_coche:
        game_over = True
    elif piedra['y'] > carretera_alto:
        piedras.remove(piedra)
```

### Carretera con líneas en movimiento

La sensación de velocidad viene de las líneas discontinuas. Su posición depende del tiempo con un módulo `% 40`, que es la distancia entre líneas, así que parecen avanzar sin fin. Con el turbo se mueven más rápido.

```python
desplazamiento = int(ahora * (240 if turbo_activo else 90)) % 40
for num_linea in range(1, NUM_CARRILES):
    linea_x = carretera_x + num_linea * ancho_carril
    for linea_y in range(carretera_y + desplazamiento, carretera_y + carretera_alto - 20, 40):
        cv2.line(imagen, (linea_x, linea_y), (linea_x, linea_y + 20), (200, 200, 200), 2)
```

### Reiniciar la partida

Todas las variables del juego se inicializan en una sola función. Se usa al empezar y al pulsar **R** tras el game over.

```python
def reiniciar_juego():
    global carril_coche, piedras, puntuacion, carga_turbo, turbo_activo, fin_turbo
    global game_over, ojos_cerrados_seguidos, ultimo_giro
    carril_coche = 2
    piedras = []
    puntuacion = 0
    carga_turbo = 0.0
    turbo_activo = False
    fin_turbo = 0
    game_over = False
    ojos_cerrados_seguidos = 0
    ultimo_giro = 0
```

---

**Resultado:**

![prototipo2](ImagenPrototipo2.png)

---

## Limitaciones conocidas

- **Espejo de emociones:** el modelo HOG + SVM es sensible a la iluminación y al encuadre. El recorte del detector Haar no es exactamente igual que las caras de FER-2013, así que algunas emociones pueden costar más de detectar. La posición de los ojos y las orejas es aproximada, no detectada.
- **Juego de conducción:** si el detector de ojos pierde un ojo durante un parpadeo largo o con reflejos en las gafas, se puede activar el turbo sin querer. En ese caso, sube `FOTOGRAMAS_OJOS_CERRADOS`.
