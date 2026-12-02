#!/bin/sh

WINEPREFIX="${WINEPREFIX:-$HOME/.wine}"
CARPETA="default"   # cámbialo por el nombre real de la carpeta

DEST="${WINEPREFIX}/drive_c/users/${USER}/AppData/LocalLow/Team Cherry/Hollow Knight Silksong/${CARPETA}"

mkdir -p "${DEST}"
cp -r -t "${DEST}" \
    "./resources/silksong/profile_id/Modded" \
    "./resources/silksong/profile_id/user2.dat"
