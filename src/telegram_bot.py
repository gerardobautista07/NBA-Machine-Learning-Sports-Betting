import os
import logging
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
)

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
AUTHORIZED_USER_ID = 8535323314

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

async def autorizado(update: Update) -> bool:
    return update.effective_user.id == AUTHORIZED_USER_ID

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await autorizado(update):
        return

    await update.message.reply_text(
        "🏀 NBA DAILY LAB\n\n"
        "Tu asistente privado está conectado.\n\n"
        "/hoy - Predicciones de hoy\n"
        "/manana - Predicciones de mañana\n"
        "/portafolio - Informe diario\n"
        "/resultados - Resultados\n"
        "/ayuda - Comandos disponibles"
    )

async def ayuda(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await autorizado(update):
        return

    await start(update, context)

async def pendiente(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await autorizado(update):
        return

    await update.message.reply_text(
        "Este módulo todavía está en construcción."
    )

def main():
    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("ayuda", ayuda))
    app.add_handler(CommandHandler("hoy", pendiente))
    app.add_handler(CommandHandler("manana", pendiente))
    app.add_handler(CommandHandler("portafolio", pendiente))
    app.add_handler(CommandHandler("resultados", pendiente))

    app.run_polling()

if __name__ == "__main__":
    main()
