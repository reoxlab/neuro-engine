"""Verifica la evaluación, la siembra y la continuidad del currículo."""

from dataclasses import replace

import numpy as np
import pytest

from neuro_engine import entrenar_curriculo as cli
from neuro_engine import entrenamiento_heats
from neuro_engine.entrenamiento_curriculo import (
    ETAPAS, FINALISTAS, TOTAL_GENERACIONES, entrenar_curriculo, evaluar_curriculo,
    indices_finalistas,
)
from neuro_engine.entrenamiento_heats import SEMILLAS_REOXLAB, sembrar_poblacion
from neuro_engine.evolucion import ConfigEvolucion, cargar_checkpoint, inicializar_poblacion


def test_aptitud_promediada_determinista():
    """Comprueba los bits de la media y de las vueltas con población fija."""
    rng = np.random.default_rng(42)
    poblacion = inicializar_poblacion(rng, 20, 98)
    etapa = replace(ETAPAS["A"], max_pasos=3)
    aptitud, vueltas = evaluar_curriculo(poblacion, etapa, 42, 1)
    repetida, vueltas_repetidas = evaluar_curriculo(poblacion, etapa, 42, 1)
    np.testing.assert_array_equal(aptitud.view(np.uint64), repetida.view(np.uint64))
    np.testing.assert_array_equal(vueltas, vueltas_repetidas)
    muestras = [
        entrenamiento_heats.evaluar_poblacion_heats(
            poblacion, semilla_generacion=np.random.SeedSequence([42, 1, r]),
            colisiones=True, tam_heat=5, max_pasos=3,
        )
        for r in range(etapa.n_evaluaciones)
    ]
    np.testing.assert_array_equal(aptitud, np.mean(muestras, axis=0))


@pytest.mark.parametrize("nombre", tuple(ETAPAS))
def test_cobertura_particiones(monkeypatch, nombre):
    """Captura los heats de nombre y verifica una aparición por repetición.

    Monkeypatch sustituye la carrera por una que registra los índices y se
    considera terminada al construirse. Se incluyen heats incompletos.
    """
    heats = []
    carrera_real = entrenamiento_heats.Carrera

    def registrar(pista, genomas, **opciones):
        """Registra cada índice codificado en genomas y devuelve la carrera."""
        heats.append(genomas[:, 0].astype(int))
        carrera = carrera_real(pista, genomas, **opciones)
        carrera.paso_num = carrera.max_pasos
        return carrera

    monkeypatch.setattr(entrenamiento_heats, "Carrera", registrar)
    etapa = replace(ETAPAS[nombre], max_pasos=1)
    poblacion = np.zeros((43, 98))
    poblacion[:, 0] = np.arange(len(poblacion))
    evaluar_curriculo(poblacion, etapa, 42, 0)
    por_repeticion = (len(poblacion) + etapa.tam_heat - 1) // etapa.tam_heat
    assert len(heats) == etapa.n_evaluaciones * por_repeticion
    for inicio in range(0, len(heats), por_repeticion):
        indices = np.concatenate(heats[inicio:inicio + por_repeticion])
        np.testing.assert_array_equal(np.sort(indices), np.arange(len(poblacion)))


@pytest.mark.parametrize("nombre", tuple(ETAPAS))
def test_generacion_por_etapa(tmp_path, nombre):
    """Ejecuta una generación de nombre y comprueba el checkpoint en tmp_path."""
    rng = np.random.default_rng(42)
    cfg = ConfigEvolucion(tam_poblacion=40)
    poblacion = inicializar_poblacion(rng, cfg.tam_poblacion, 98)
    etapa = replace(ETAPAS[nombre], generaciones=1, max_pasos=3)
    historial = entrenar_curriculo(
        poblacion, cfg, rng, nombre=nombre, etapa=etapa, semilla=42,
        inicio=0, generacion=0, salida=tmp_path,
    )
    nueva, generacion, _, meta = cargar_checkpoint(tmp_path / "checkpoint-gen-001")
    assert len(historial) == generacion == 1
    assert nueva.shape == poblacion.shape
    assert meta["fase"] == 3
    assert meta["etapa"] == nombre
    assert meta["tam_heat"] == etapa.tam_heat
    assert meta["n_evaluaciones"] == etapa.n_evaluaciones
    assert meta["max_pasos"] == etapa.max_pasos
    assert meta["total_generaciones"] == TOTAL_GENERACIONES == 18


def test_siembra_finalistas_y_log(tmp_path, capsys):
    """Comprueba siembra y aptitudes iniciales registradas en tmp_path y capsys."""
    ruta = SEMILLAS_REOXLAB
    if not ruta.is_file():
        ruta = tmp_path / "genomas.npz"
        np.savez(ruta, genomas=np.random.default_rng(7).normal(size=(100, 98)))
    rng = np.random.default_rng(42)
    poblacion = sembrar_poblacion(ruta, rng)
    assert len(poblacion) == 200
    finalistas = indices_finalistas(poblacion, ruta)
    assert finalistas == {i: i for i in FINALISTAS}
    etapa = replace(ETAPAS["A"], generaciones=1, max_pasos=1)
    historial = entrenar_curriculo(
        poblacion, ConfigEvolucion(), rng, nombre="A", etapa=etapa, semilla=42,
        inicio=0, generacion=0, salida=tmp_path, finalistas=finalistas,
    )
    log = capsys.readouterr().out
    aptitudes, _ = evaluar_curriculo(poblacion, etapa, 42, 0)
    for i in FINALISTAS:
        assert historial[0]["finalistas"][i] == aptitudes[i]
        assert f"finalista ReoxLab {i}: aptitud={aptitudes[i]:.2f}" in log


def test_resume_a_b(tmp_path, monkeypatch):
    """Rechaza A incompleta, reanuda A y pasa a B con archivos de tmp_path."""
    rng = np.random.default_rng(42)
    cfg = ConfigEvolucion(tam_poblacion=20)
    poblacion = inicializar_poblacion(rng, cfg.tam_poblacion, 98)
    etapa_a = replace(ETAPAS["A"], generaciones=2, max_pasos=1)
    etapa_b = replace(ETAPAS["B"], max_pasos=1)
    monkeypatch.setitem(ETAPAS, "B", etapa_b)
    entrenar_curriculo(
        poblacion, cfg, rng, nombre="A", etapa=etapa_a, semilla=42,
        inicio=0, generacion=0, salida=tmp_path,
    )
    base = ["--salida", str(tmp_path), "--resume"]
    incompleto = str(tmp_path / "checkpoint-gen-001")
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--etapa", "B", *base, incompleto])
    esperada, _, _, _ = cargar_checkpoint(tmp_path / "checkpoint-gen-002")
    assert cli.main(["--etapa", "A", *base, incompleto]) == 0
    final_a = str(tmp_path / "checkpoint-gen-002")
    reanudada, _, _, _ = cargar_checkpoint(final_a)
    np.testing.assert_array_equal(esperada, reanudada)
    assert cli.main(["--etapa", "B", "--generaciones", "1", *base, final_a]) == 0
    _, generacion, _, meta = cargar_checkpoint(tmp_path / "checkpoint-gen-003")
    assert (generacion, meta["etapa"], meta["inicio_etapa"]) == (3, "B", 2)


def test_exportacion_checkpoint_final_c(tmp_path, monkeypatch):
    """Prueba la CLI con un checkpoint de juguete y comprueba criterio y archivos.

    Monkeypatch sustituye la simulación de 6000 pasos por aptitudes conocidas
    con empates, para comprobar el orden exacto del script de fase 2.
    """
    import json

    from neuro_engine import entrenamiento_curriculo
    from neuro_engine.evolucion import guardar_checkpoint

    rng = np.random.default_rng(42)
    poblacion = inicializar_poblacion(rng, 105, 98)
    aptitudes = (np.arange(len(poblacion)) % 7).astype(float)
    checkpoint = tmp_path / "checkpoint-gen-018"
    guardar_checkpoint(checkpoint, poblacion, 18, rng, meta={"fase": 3, "etapa": "C", "fin_etapa": 18})

    def aptitudes_fijas(genomas, *, semilla_generacion, colisiones, max_pasos):
        """Comprueba genomas y parámetros de evaluación y devuelve las aptitudes controladas."""
        np.testing.assert_array_equal(genomas, poblacion)
        assert semilla_generacion.entropy == [42, 999]
        assert colisiones and max_pasos == 6000
        return aptitudes

    monkeypatch.setattr(entrenamiento_curriculo, "evaluar_poblacion_heats", aptitudes_fijas)
    salida = tmp_path / "ReoxLab-v5"
    assert cli.main(["--exportar", "--salida", str(salida), "--resume", str(checkpoint)]) == 0
    seleccion = np.argsort(-aptitudes)[:100]
    with np.load(salida / "genomas.npz") as datos:
        np.testing.assert_array_equal(datos["genomas"], poblacion[seleccion])
        np.testing.assert_array_equal(datos["aptitudes"], aptitudes[seleccion])
    meta = json.loads((salida / "escuderia.json").read_text(encoding="utf-8"))
    assert meta["generaciones"] == 18 and meta["mejor_aptitud"] == aptitudes.max()
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--exportar", "--salida", str(salida), "--resume", str(checkpoint)])


def test_resume_fase2_reinicia_indice_del_curriculo(tmp_path, monkeypatch):
    """Inicia A desde el checkpoint de fase 2 y conserva sus finalistas."""
    from neuro_engine.evolucion import guardar_checkpoint

    rng = np.random.default_rng(42)
    ruta = tmp_path / "genomas.npz"
    np.savez(ruta, genomas=rng.normal(size=(100, 98)))
    poblacion = sembrar_poblacion(ruta, rng)[::-1]
    cfg = ConfigEvolucion()
    base = tmp_path / "checkpoint-gen-017"
    guardar_checkpoint(
        base, poblacion, 17, rng, meta={"fase": 2, "semilla": 42}, config=cfg,
        total_generaciones=17,
    )
    monkeypatch.setattr(cli, "SEMILLAS_REOXLAB", ruta)
    monkeypatch.setitem(ETAPAS, "A", replace(ETAPAS["A"], max_pasos=1))
    assert cli.main([
        "--etapa", "A", "--generaciones", "1", "--salida", str(tmp_path), "--resume", str(base),
    ]) == 0
    _, generacion, _, meta = cargar_checkpoint(tmp_path / "checkpoint-gen-001")
    assert generacion == 1 and meta["inicio_etapa"] == 0
    assert set(meta["estadisticas"]["finalistas"]) == {str(i) for i in FINALISTAS}
