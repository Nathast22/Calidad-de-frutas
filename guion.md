Yo soy Nathalie y desarrollé la parte de modelos clásicos. Comparamos una línea base, un SVM lineal y un Random Forest para clasificar la calidad de las frutas.” 

En la carpeta own reunimos 50 fotos propias, etiquetadas por calidad y tamaño. Para que los modelos clásicos puedan analizarlas, convertimos cada imagen en 69 características
Cuarenta y ocho describen el color: son histogramas con 16 intervalos para cada canal HSV —matiz, saturación y  valor(o brillo)—. Seis más resumen esos canales con su media y desviación estándar. Diez describen la textura con LBP, que registra patrones locales como zonas lisas o rugosas. Las últimas cinco describen la forma: área ocupada, circularidad, solidez del contorno, proporción entre largo y ancho, y diámetro normalizado, que mide el tamaño aparente de la fruta dentro de la foto.”
También desarrollamos un módulo para estimar tamaño. Calculamos diameter_norm, que mide el tamaño aparente de la fruta respecto a la imagen. El script size.py obtiene dos umbrales por tipo de fruta, usando los percentiles 33 y 67, y asigna pequeño, mediano o grande. Así comparamos, por ejemplo, una manzana con otras manzanas. Es un tamaño relativo a la foto y depende de mantener una distancia de captura parecida

Para elegir parámetros, usamos validación cruzada de tres pliegues dentro del entrenamiento: en cada ronda se entrena con dos partes y se valida con la tercera, hasta que las tres hayan servido para validar. En cada ronda, el modelo aprende con dos y se valida con la tercera. Repetimos el proceso hasta que cada parte haya servido para validar y promediamos los resultados. El conjunto de prueba queda aparte.

Para el SVM probamos varios valores de C. C controla cuánto penaliza el modelo los errores de entrenamiento: un valor más alto intenta corregir más errores, mientras que uno más bajo favorece una frontera más sencilla. El mejor promedio de validación se obtuvo con C igual a 1 


En la prueba general, el F1 macro fue 0,229 para la línea base, 0,866 para SVM y 0,945 para Random Forest. Por eso Random Forest fue el mejor de los modelos clásicos en el conjunto combinado. Su configuración seleccionada tuvo 200 árboles: cada árbol vota por una clase y el bosque combina esos votos. El mejor ajuste no limitó la profundidad y exigió una muestra por hoja. Este resultado es el mejor entre las configuraciones que probamos; no garantiza que sea el mejor en cualquier conjunto de fotos.” 

Al separar los resultados por fuente, Random Forest obtuvo F1 macro de 0,973 en Kaggle y 0,926 en OneDrive. En nuestras fotos obtuvo 0,467; el SVM obtuvo 0,556. Ese resultado propio se calculó con solo seis imágenes, dos por clase. Ambos modelos clasificaron correctamente las dos clase Good, pero confundieron las dos Regular. Kaggle no tiene clase Regular, así que su F1 promedia solo Bad y Good. 

Además, las seis fotos propias son una muestra pequeña: tomamos 50 en total, pero usamos seis nuevas como prueba.
Concluimos que Random Forest fue el mejor en la prueba combinada,
e Interpretamos el resultado de las fotos propias como una señal de que los modelos podrían generalizar peor a imágenes tomadas en nuestras condiciones, pero seis casos no bastan para afirmarlo con seguridad 
