# NBA Daily Lab adapter (fase 1)

Este paquete añade un ejecutor diario al repositorio existente.

## Qué hace
- Consulta OddsPapi: fixtures NBA (tournamentId 132), cuotas FanDuel y catálogo de mercados.
- Construye el DataFrame de cuotas principales.
- Reutiliza `main.get_json_data`, `main.to_data_frame`, `main.load_schedule` y `main.create_todays_games_data`.
- Carga los dos modelos XGBoost y sus calibradores.
- Produce CSV y JSON diarios en `Data/Daily_System/`.
- GitHub Actions lo ejecuta cada día y versiona los archivos generados.

## Requisito
En GitHub, crear el secreto del repositorio `ODDSPAPI_API_KEY` con la clave de OddsPapi. No pegar claves en el código ni en Telegram.

## Importante: estado de integración
Este es un adaptador inicial basado en las llamadas y estructuras que aparecen en el notebook. La compatibilidad final debe validarse ejecutando el workflow en el repositorio real: especialmente los nombres de outcomes FanDuel (`1`/`2`) y las versiones de dependencias del entorno que produjo los calibradores. No publica todavía resultados en Telegram ni implementa las respuestas dinámicas de `/hoy`, `/manana` y `/resultados`; eso requiere conectar el Worker a los JSON diarios en una segunda fase.
