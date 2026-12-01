"""Pruebas de la sonda de selección v6: determinismo, promediado y caso idx 0."""

import numpy as np
import pytest

from neuro_engine import sonda_seleccion
from neuro_engine.entrenamiento_curriculo import exportar_escuderia
from neuro_engine.entrenamiento_heats import SEMILLAS_REOXLAB, evaluar_poblacion_heats
from neuro_engine.evolucion import ConfigEvolucion, guardar_checkpoint, inicializar_poblacion
from neuro_engine.sonda_seleccion import (
    ResultadoSonda,
    orden_seleccion,
    sondear_seleccion,
)


def test_sonda_determinista_bit_a_bit():
    """Repetir la misma sonda da las mismas matrices, medias y orden byte por byte."""
    rng = np.random.default_rng(7)
    poblacion = inicializar_poblacion(rng, 10, 98)
    args = dict(n_heats=2, max_pasos=12, tam_heat=5)
    a = sondear_seleccion(poblacion, **args)
    b = sondear_seleccion(poblacion, **args)
    for campo in (
        "aptitudes", "vueltas", "adelantamientos", "choques",
        "aptitud_media", "vueltas_medias", "adelantamientos_medios",
        "choques_medios", "vueltas_minimas",
    ):
        assert getattr(a, campo).tobytes() == getattr(b, campo).tobytes()
    assert a.orden.tolist() == b.orden.tolist()
    assert a.es_finalista.tolist() == b.es_finalista.tolist()
    assert a.semillas == b.semillas == [[42, 999, 0], [42, 999, 1]]
    assert (a.n_heats, a.max_pasos, a.tam_heat) == (2, 12, 5)


def test_promediado_multi_heat_contra_evaluador_directo():
    """La media de la sonda coincide con la media de 3 llamadas directas al evaluador."""
    rng = np.random.default_rng(11)
    poblacion = inicializar_poblacion(rng, 10, 98)
    resultado = sondear_seleccion(poblacion, n_heats=3, max_pasos=12, tam_heat=5)
    aptitudes, vueltas, adelantamientos, choques = [], [], [], []
    for repeticion in range(3):
        v = np.zeros(len(poblacion), dtype=np.int64)
        a = np.zeros(len(poblacion), dtype=np.int64)
        c = np.zeros(len(poblacion), dtype=np.int64)
        aptitudes.append(evaluar_poblacion_heats(
            poblacion, semilla_generacion=np.random.SeedSequence([42, 999, repeticion]),
            colisiones=True, max_pasos=12, tam_heat=5,
            vueltas=v, adelantamientos=a, choques=c,
        ))
        vueltas.append(v)
        adelantamientos.append(a)
        choques.append(c)
    np.testing.assert_array_equal(resultado.aptitudes, np.array(aptitudes))
    np.testing.assert_array_equal(resultado.vueltas, np.array(vueltas))
    np.testing.assert_array_equal(resultado.adelantamientos, np.array(adelantamientos))
    np.testing.assert_array_equal(resultado.choques, np.array(choques))
    np.testing.assert_array_equal(resultado.aptitud_media, np.mean(aptitudes, axis=0))
    np.testing.assert_array_equal(resultado.vueltas_medias, np.mean(vueltas, axis=0))
    np.testing.assert_array_equal(
        resultado.adelantamientos_medios, np.mean(adelantamientos, axis=0))
    np.testing.assert_array_equal(resultado.choques_medios, np.mean(choques, axis=0))
    assert resultado.orden.tolist() == orden_seleccion(
        resultado.vueltas_medias, resultado.aptitud_media,
        resultado.choques_medios).tolist()


def test_orden_seleccion_prioriza_vueltas_y_desempata_por_choques():
    """Las vueltas mandan sobre la aptitud y los choques solo desempatan."""
    vueltas = np.array([1.0, 1.0, 0.5])
    aptitud = np.array([100.0, 200.0, 999.0])
    choques = np.array([5.0, 1.0, 0.0])
    assert orden_seleccion(vueltas, aptitud, choques).tolist() == [1, 0, 2]
    empatados = orden_seleccion(
        np.array([2.0, 2.0]), np.array([500.0, 500.0]), np.array([9.0, 3.0]))
    assert empatados.tolist() == [1, 0]
    with pytest.raises(ValueError, match="igual longitud"):
        orden_seleccion(np.array([1.0]), np.array([1.0, 2.0]), np.array([0.0]))


def test_heat_de_suerte_no_encabeza(monkeypatch):
    """Un genoma con una heat de suerte y dos en cero no encabeza la selección."""
    por_repeticion = [
        dict(aptitudes=np.array([10000.0, 2000.0, 1000.0]),
             vueltas=np.array([2, 1, 1]),
             adelantamientos=np.array([40, 10, 5]),
             choques=np.array([5, 2, 1])),
        dict(aptitudes=np.array([0.0, 2000.0, 1000.0]),
             vueltas=np.array([0, 1, 1]),
             adelantamientos=np.array([0, 10, 5]),
             choques=np.array([8, 2, 1])),
        dict(aptitudes=np.array([0.0, 2000.0, 1000.0]),
             vueltas=np.array([0, 1, 1]),
             adelantamientos=np.array([0, 10, 5]),
             choques=np.array([8, 2, 1])),
    ]
    llamadas = {"n": 0}

    def evaluar_falso(poblacion, *, semilla_generacion, colisiones, max_pasos,
                      tam_heat, vueltas, adelantamientos, choques, **ajustes):
        """Devuelve la repetición que toca y rellena los arreglos de salida."""
        repeticion = por_repeticion[llamadas["n"]]
        llamadas["n"] += 1
        assert semilla_generacion.entropy == [42, 999, llamadas["n"] - 1]
        assert colisiones and max_pasos == 18000 and tam_heat == 20
        vueltas[:] = repeticion["vueltas"]
        adelantamientos[:] = repeticion["adelantamientos"]
        choques[:] = repeticion["choques"]
        return repeticion["aptitudes"]

    monkeypatch.setattr(sonda_seleccion, "evaluar_poblacion_heats", evaluar_falso)
    poblacion = np.zeros((3, 98))
    resultado = sondear_seleccion(poblacion)
    assert llamadas["n"] == 3
    assert resultado.aptitud_media[0] == pytest.approx(10000.0 / 3)
    assert resultado.vueltas_medias[0] == pytest.approx(2.0 / 3)
    assert resultado.vueltas_minimas[0] == 0
    assert not resultado.es_finalista[0]
    assert resultado.es_finalista[1] and resultado.es_finalista[2]
    assert resultado.orden.tolist() == [1, 2, 0]


def test_sonda_rechaza_parametros_invalidos():
    """n_heats y max_pasos deben ser enteros positivos; hiperparametros, del tipo esperado."""
    poblacion = np.zeros((2, 98))
    with pytest.raises(ValueError, match="n_heats"):
        sondear_seleccion(poblacion, n_heats=0)
    with pytest.raises(ValueError, match="max_pasos"):
        sondear_seleccion(poblacion, max_pasos=0)
    with pytest.raises(TypeError, match="hiperparametros"):
        sondear_seleccion(poblacion, hiperparametros="v6")


def test_evaluador_rechaza_arreglos_de_salida_con_forma_erronea():
    """Los arreglos adelantamientos/choques con forma distinta a la población se rechazan."""
    poblacion = np.zeros((4, 98))
    args = dict(semilla_generacion=7, colisiones=True, max_pasos=12)
    with pytest.raises(ValueError, match="adelantamientos"):
        evaluar_poblacion_heats(poblacion, adelantamientos=np.zeros(3), **args)
    with pytest.raises(ValueError, match="choques"):
        evaluar_poblacion_heats(poblacion, choques=np.zeros((4, 2)), **args)


def test_exportacion_v6_usa_la_sonda_y_guarda_sus_medias(tmp_path, monkeypatch):
    """La exportación v6 ordena por la sonda y guarda medias, mínimas y finalista."""
    import json

    from neuro_engine import entrenamiento_curriculo

    rng = np.random.default_rng(42)
    poblacion = inicializar_poblacion(rng, 105, 98)
    aptitud_media = np.arange(len(poblacion), dtype=float)
    orden = np.argsort(-aptitud_media)
    falso = ResultadoSonda(
        aptitudes=np.tile(aptitud_media, (3, 1)),
        vueltas=np.ones((3, len(poblacion)), dtype=np.int64),
        adelantamientos=np.zeros((3, len(poblacion)), dtype=np.int64),
        choques=np.zeros((3, len(poblacion)), dtype=np.int64),
        aptitud_media=aptitud_media,
        vueltas_medias=np.ones(len(poblacion)),
        adelantamientos_medios=np.zeros(len(poblacion)),
        choques_medios=np.zeros(len(poblacion)),
        vueltas_minimas=np.ones(len(poblacion), dtype=np.int64),
        es_finalista=np.ones(len(poblacion), dtype=bool),
        orden=orden, semillas=[[42, 999, 0], [42, 999, 1], [42, 999, 2]],
    )
    capturado = {}

    def sonda_falsa(pob, **kwargs):
        """Devuelve el resultado fabricado y guarda los kwargs recibidos."""
        capturado.update(kwargs)
        return falso

    monkeypatch.setattr(entrenamiento_curriculo, "sondear_seleccion", sonda_falsa)
    checkpoint = tmp_path / "checkpoint-gen-018"
    guardar_checkpoint(checkpoint, poblacion, 18, rng,
                       meta={"fase": 3, "etapa": "C", "fin_etapa": 18})
    salida = tmp_path / "ReoxLab-v6"
    assert exportar_escuderia(checkpoint, salida, metodo="v6") == salida
    assert capturado["checkpoint"] == tmp_path / "ReoxLab-v6.sonda-checkpoint.npz"
    with np.load(salida / "genomas.npz") as datos:
        assert set(datos.files) == {
            "genomas", "aptitudes", "vueltas_medias",
            "adelantamientos_medios", "choques_medios",
            "vueltas_minimas", "es_finalista",
        }
        np.testing.assert_array_equal(datos["genomas"], poblacion[orden[:100]])
        np.testing.assert_array_equal(datos["aptitudes"], aptitud_media[orden[:100]])
        np.testing.assert_array_equal(
            datos["vueltas_medias"], np.ones(100))
        np.testing.assert_array_equal(
            datos["vueltas_minimas"], np.ones(100, dtype=np.int64))
        np.testing.assert_array_equal(
            datos["es_finalista"], np.ones(100, dtype=bool))
    meta = json.loads((salida / "escuderia.json").read_text(encoding="utf-8"))
    assert meta["sonda"] == "v6" and meta["n_heats"] == 3
    assert meta["max_pasos"] == 18000 and meta["mejor_aptitud"] == 104.0
    assert meta["tam_heat"] == 20
    assert "no comparable con la mejor_aptitud de v5" in meta["mejor_aptitud_nota"]
    assert meta["semillas"] == [[42, 999, 0], [42, 999, 1], [42, 999, 2]]
    with pytest.raises(ValueError, match="Metodo de exportación"):
        exportar_escuderia(checkpoint, tmp_path / "otra", metodo="v7")


# Finalistas del heat oficial corto de Mónaco 2026-11-30 (5 de 24).
FINALISTAS_OFICIALES_V5 = {3, 13, 17, 4, 16}


def test_caso_idx0_farmeador_no_encabeza_y_finalista_si():
    """El idx 0 (1.º en la sonda corta de v5) no encabeza la sonda larga.

    Población reducida de 10 genomas v5 reales: el farmeador idx 0, los 5
    finalistas oficiales y los genomas 7, 2, 6 y 5. Con 3 heats de 12000
    pasos (~200 s, ~4 vueltas) medidos en Magi, el orden es
    [13, 4, 2, 3, 7, 0, 16, 5, 17, 6]: encabeza el idx 13, finalista
    oficial y de sonda con 4.00 vueltas medias, y el idx 0 cae al 6.º
    puesto con 2.67 vueltas medias y un heat en cero. Se usan 12000 pasos
    en lugar de los 18000 por defecto para que el test quede por debajo de
    ~2 min (122.7 s en proceso aislado, ~110 s con Numba ya caliente); la
    sonda de 18000 con 20 genomas está medida en la spec y da el mismo
    veredicto (idx 0 9.º de 20). Solo evalúa, no entrena.
    """
    if not SEMILLAS_REOXLAB.is_file():
        pytest.skip("Falta la escudería v5 en ../autodromo/escuderias/ReoxLab/")
    with np.load(SEMILLAS_REOXLAB) as datos:
        genomas = datos["genomas"]
        aptitudes_guardadas = datos["aptitudes"]
    indices_v5 = [0, 3, 13, 17, 4, 16, 7, 2, 6, 5]
    assert aptitudes_guardadas[0] == aptitudes_guardadas.max()
    resultado = sondear_seleccion(
        genomas[indices_v5], n_heats=3, max_pasos=12000)
    orden_v5 = [indices_v5[j] for j in resultado.orden]
    assert orden_v5[0] == 13
    assert orden_v5[0] in FINALISTAS_OFICIALES_V5
    assert resultado.es_finalista[resultado.orden[0]]
    assert resultado.vueltas_medias[resultado.orden[0]] >= 3.5
    posicion_idx0 = orden_v5.index(0)
    assert posicion_idx0 >= 5
    pos0 = indices_v5.index(0)
    assert resultado.vueltas_minimas[pos0] == 0
    assert not resultado.es_finalista[pos0]
    assert (resultado.vueltas_medias[pos0]
            < resultado.vueltas_medias[resultado.orden[0]])
    assert (resultado.aptitud_media[pos0]
            < resultado.aptitud_media[resultado.orden[0]])


def test_orden_seleccion_rechaza_entradas_mal_formadas():
    """Escalares, arreglos 2-D, NaN e infinitos se rechazan con ValueError claro."""
    buenas = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="1-D"):
        orden_seleccion(np.array(1.0), buenas, buenas)
    with pytest.raises(ValueError, match="1-D"):
        orden_seleccion(np.ones((2, 2)), buenas, buenas)
    with pytest.raises(ValueError, match="NaN"):
        orden_seleccion(np.array([1.0, np.nan]), buenas, buenas)
    with pytest.raises(ValueError, match="infinitos"):
        orden_seleccion(buenas, np.array([1.0, np.inf]), buenas)
    with pytest.raises(ValueError, match="infinitos"):
        orden_seleccion(buenas, buenas, np.array([0.0, -np.inf]))
    assert orden_seleccion(
        np.array([]), np.array([]), np.array([])).tolist() == []


def test_sonda_rechaza_semillas_invalidas():
    """Las semillas deben ser enteros no negativos; flotantes, negativas o texto se rechazan."""
    poblacion = np.zeros((2, 98))
    with pytest.raises(ValueError, match="semilla_base"):
        sondear_seleccion(poblacion, semilla_base=-1)
    with pytest.raises(ValueError, match="semilla_base"):
        sondear_seleccion(poblacion, semilla_base=1.5)
    with pytest.raises(ValueError, match="semilla_base"):
        sondear_seleccion(poblacion, semilla_base=True)
    with pytest.raises(ValueError, match="semilla_exportacion"):
        sondear_seleccion(poblacion, semilla_exportacion=-5)
    with pytest.raises(ValueError, match="semilla_exportacion"):
        sondear_seleccion(poblacion, semilla_exportacion="999")


def test_orden_seleccion_desempata_por_indice_original():
    """Si vueltas, aptitud y choques empatan, manda el menor índice original."""
    assert orden_seleccion(
        np.array([2.0, 2.0, 2.0]), np.array([500.0, 500.0, 500.0]),
        np.array([3.0, 3.0, 3.0])).tolist() == [0, 1, 2]
    assert orden_seleccion(
        np.array([2.0, 1.0, 2.0]), np.array([5.0, 9.0, 5.0]),
        np.array([1.0, 0.0, 1.0])).tolist() == [0, 2, 1]


def test_sondear_propara_hiperparametros_reales(monkeypatch):
    """Un Hiperparametros real llega al evaluador con sus coeficientes y su ancho oculto."""
    from neuro_engine.hiperparametros import Hiperparametros, HiperparametrosEngine

    capturadas = []

    def evaluar_falso(poblacion, *, semilla_generacion, colisiones, max_pasos,
                      tam_heat, vueltas, adelantamientos, choques, **ajustes):
        """Captura los kwargs del evaluador y devuelve aptitudes nulas."""
        capturadas.append(dict(ajustes, semilla=list(semilla_generacion.entropy),
                               max_pasos=max_pasos, tam_heat=tam_heat))
        vueltas[:] = 0
        adelantamientos[:] = 0
        choques[:] = 0
        return np.zeros(len(poblacion))

    monkeypatch.setattr(sonda_seleccion, "evaluar_poblacion_heats", evaluar_falso)
    motor = HiperparametrosEngine(
        coef_a=1.5, coef_b=30.0, coef_c=10.0, coef_d=40.0, bonus_vuelta=600.0,
        n_oculta=5, stall_pasos=120, stall_avance_min=2.0)
    for config in (Hiperparametros(engine=motor), motor):
        capturadas.clear()
        resultado = sondear_seleccion(
            np.zeros((3, 98)), n_heats=2, max_pasos=12, tam_heat=5,
            hiperparametros=config)
        assert len(capturadas) == 2
        for llamada in capturadas:
            assert llamada["coef_a"] == 1.5
            assert llamada["coef_b"] == 30.0
            assert llamada["coef_c"] == 10.0
            assert llamada["coef_d"] == 40.0
            assert llamada["bonus_vuelta"] == 600.0
            assert llamada["n_oculta"] == 5
            assert llamada["stall_pasos"] == 120
            assert llamada["stall_avance_min"] == 2.0
        assert capturadas[0]["semilla"] == [42, 999, 0]
        assert capturadas[1]["semilla"] == [42, 999, 1]
        assert resultado.orden.tolist() == [0, 1, 2]


def test_cli_sonda_llega_a_la_exportacion(monkeypatch, tmp_path):
    """--sonda v6, --sonda v5 y el defecto llegan como metodo a exportar_escuderia."""
    from neuro_engine import entrenar_curriculo

    capturadas = {}

    def exportar_falso(checkpoint, salida, *, metodo="v5"):
        """Registra el metodo recibido y devuelve la salida sin tocar disco."""
        capturadas["metodo"] = metodo
        capturadas["checkpoint"] = checkpoint
        capturadas["salida"] = salida
        return salida

    monkeypatch.setattr(entrenar_curriculo, "exportar_escuderia", exportar_falso)
    base = ["--exportar", "--resume", "runs/curriculo/checkpoint-gen-018",
            "--salida", str(tmp_path / "ReoxLab-v6")]
    assert entrenar_curriculo.main(base + ["--sonda", "v6"]) == 0
    assert capturadas["metodo"] == "v6"
    assert entrenar_curriculo.main(base + ["--sonda", "v5"]) == 0
    assert capturadas["metodo"] == "v5"
    assert entrenar_curriculo.main(base) == 0
    assert capturadas["metodo"] == "v5"


def test_cli_sonda_con_etapa_se_rechaza():
    """--sonda con --etapa no se ignora en silencio: el CLI lo rechaza con error."""
    from neuro_engine import entrenar_curriculo

    with pytest.raises(SystemExit):
        entrenar_curriculo.main(
            ["--etapa", "C", "--sonda", "v6", "--salida", "runs/salida"])


def test_exportacion_v6_extremo_a_extremo_con_sonda_real(tmp_path, monkeypatch):
    """La exportación v6 con la sonda real guarda es_finalista y vueltas_minimas.

    Checkpoint de 100 genomas (los 10 reales del caso idx 0 repetidos 10
    veces) y sonda real, sin fabricar el resultado: el monkeypatch solo
    acorta los heats a 600 pasos, porque la exportación completa con los
    18000 pasos por defecto tardaría ~20 min (15 heats de 20 autos). La
    sonda con los valores por defecto reales se ejercita sin mock en
    test_sonda_defecto_10_genomas_sin_mock. Medido en Magi: 39 s en
    proceso aislado. Solo evalúa, no entrena.
    """
    import json

    from neuro_engine import entrenamiento_curriculo
    from neuro_engine.sonda_seleccion import sondear_seleccion as sondear_real

    if not SEMILLAS_REOXLAB.is_file():
        pytest.skip("Falta la escudería v5 en ../autodromo/escuderias/ReoxLab/")
    with np.load(SEMILLAS_REOXLAB) as datos:
        genomas = datos["genomas"]
    indices_v5 = [0, 3, 13, 17, 4, 16, 7, 2, 6, 5]
    poblacion = np.tile(genomas[indices_v5], (10, 1))
    assert len(poblacion) == 100
    capturado = {}

    def sonda_real_corta(poblacion_sondeada, **kwargs):
        """Llama a la sonda real con heats cortos y guarda su resultado.

        Reenvía el checkpoint que pasa exportar_escuderia para que el
        test ejercite el guardado parcial real de la exportación.
        """
        capturado["resultado"] = sondear_real(
            poblacion_sondeada, max_pasos=600,
            checkpoint=kwargs.get("checkpoint"))
        return capturado["resultado"]

    monkeypatch.setattr(entrenamiento_curriculo, "sondear_seleccion", sonda_real_corta)
    rng = np.random.default_rng(42)
    checkpoint = tmp_path / "checkpoint-gen-018"
    guardar_checkpoint(checkpoint, poblacion, 18, rng,
                       meta={"fase": 3, "etapa": "C", "fin_etapa": 18})
    salida = tmp_path / "ReoxLab-v6"
    assert exportar_escuderia(checkpoint, salida, metodo="v6") == salida
    checkpoint_sonda = tmp_path / "ReoxLab-v6.sonda-checkpoint.npz"
    assert checkpoint_sonda.is_file()
    with np.load(checkpoint_sonda) as datos:
        assert int(datos["repeticiones_completadas"]) == 3
    resultado = capturado["resultado"]
    orden = resultado.orden[:100]
    with np.load(salida / "genomas.npz") as datos:
        assert set(datos.files) == {
            "genomas", "aptitudes", "vueltas_medias",
            "adelantamientos_medios", "choques_medios",
            "vueltas_minimas", "es_finalista",
        }
        np.testing.assert_array_equal(datos["genomas"], poblacion[orden])
        np.testing.assert_array_equal(
            datos["vueltas_minimas"], resultado.vueltas_minimas[orden])
        np.testing.assert_array_equal(
            datos["es_finalista"], resultado.es_finalista[orden])
        np.testing.assert_array_equal(
            datos["es_finalista"], datos["vueltas_minimas"] >= 1)
    meta = json.loads((salida / "escuderia.json").read_text(encoding="utf-8"))
    assert meta["tam_heat"] == 20
    assert "no comparable con la mejor_aptitud de v5" in meta["mejor_aptitud_nota"]


def test_sonda_defecto_10_genomas_sin_mock():
    """La sonda con los valores por defecto reales (3x18000, 20 autos) ordena sin mock.

    Población reducida de 10 genomas v5 reales del caso idx 0: con 18000
    pasos el orden es [13, 4, 3, 7, 2, 16, 5, 0, 17, 6]; el idx 13
    encabeza como finalista de sonda con 7.00 vueltas medias y el idx 0
    cae al 8.º con 2.67 vueltas medias y un heat en cero. La exportación
    guarda vueltas_minimas y es_finalista, así que desde lo exportado se
    distingue el idx 16 (4.00 vueltas medias, un heat en cero, no
    finalista) de un finalista consistente. Medido en Magi: 142.5 s en
    proceso aislado con Numba frío; en suite, con Numba ya caliente,
    este test y el del caso idx 0 juntos tardan ~177 s. Solo evalúa, no
    entrena.
    """
    if not SEMILLAS_REOXLAB.is_file():
        pytest.skip("Falta la escudería v5 en ../autodromo/escuderias/ReoxLab/")
    with np.load(SEMILLAS_REOXLAB) as datos:
        genomas = datos["genomas"]
    indices_v5 = [0, 3, 13, 17, 4, 16, 7, 2, 6, 5]
    resultado = sondear_seleccion(genomas[indices_v5])
    orden_v5 = [indices_v5[j] for j in resultado.orden]
    assert orden_v5 == [13, 4, 3, 7, 2, 16, 5, 0, 17, 6]
    assert resultado.es_finalista[resultado.orden[0]]
    assert resultado.vueltas_medias[resultado.orden[0]] == pytest.approx(7.0)
    pos0 = indices_v5.index(0)
    assert resultado.vueltas_minimas[pos0] == 0
    assert not resultado.es_finalista[pos0]
    pos16 = indices_v5.index(16)
    assert resultado.vueltas_medias[pos16] == pytest.approx(4.0)
    assert resultado.vueltas_minimas[pos16] == 0
    assert not resultado.es_finalista[pos16]
    np.testing.assert_array_equal(
        resultado.es_finalista, resultado.vueltas_minimas >= 1)


def test_sondear_pasa_pits_y_sesion_por_defecto(monkeypatch):
    """Un Hiperparametros completo aporta pits y sesión; lo explícito manda."""
    from neuro_engine.hiperparametros import (
        Hiperparametros, HiperparametrosEngine, HiperparametrosPits,
        HiperparametrosSesion,
    )

    capturadas = []

    def evaluar_falso(poblacion, *, semilla_generacion, colisiones, max_pasos,
                      tam_heat, vueltas, adelantamientos, choques, **ajustes):
        """Captura los kwargs del evaluador y devuelve aptitudes nulas."""
        capturadas.append(dict(
            ajustes, max_pasos=max_pasos, tam_heat=tam_heat,
            semilla=list(semilla_generacion.entropy)))
        vueltas[:] = 0
        adelantamientos[:] = 0
        choques[:] = 0
        return np.zeros(len(poblacion))

    monkeypatch.setattr(sonda_seleccion, "evaluar_poblacion_heats", evaluar_falso)
    config = Hiperparametros(
        pits=HiperparametrosPits(
            pit_umbral_desgaste=0.8, compuesto_inicial="blando",
            pit_caudal=60.0, plan_compuestos=("blando", "medio")),
        sesion=HiperparametrosSesion(tam_heat=5, max_pasos=60))
    resultado = sondear_seleccion(
        np.zeros((3, 98)), n_heats=2, hiperparametros=config, verbose=False)
    assert len(capturadas) == 2
    for llamada in capturadas:
        assert llamada["max_pasos"] == 60
        assert llamada["tam_heat"] == 5
        assert llamada["clave_clima"] == "monaco"
        assert llamada["pista"].clave_pista == "monaco"
        assert llamada["pits"]["pit_umbral_desgaste"] == 0.8
        assert llamada["pits"]["compuesto_inicial"] == "blando"
        assert llamada["pits"]["pit_caudal"] == 60.0
        assert llamada["pits"]["plan_compuestos"] == ("blando", "medio")
    assert resultado.orden.tolist() == [0, 1, 2]
    # Lo explícito sobrescribe los defectos de la sesión y de pits.
    capturadas.clear()
    sondear_seleccion(
        np.zeros((3, 98)), n_heats=1, max_pasos=24, tam_heat=7,
        hiperparametros=config, pits={"pit_caudal": 33.0}, verbose=False)
    assert len(capturadas) == 1
    assert capturadas[0]["max_pasos"] == 24
    assert capturadas[0]["tam_heat"] == 7
    assert capturadas[0]["pits"] == {"pit_caudal": 33.0}
    # Solo motor: sin pits ni sesión que aportar.
    capturadas.clear()
    sondear_seleccion(
        np.zeros((3, 98)), n_heats=1, max_pasos=12, tam_heat=5,
        hiperparametros=HiperparametrosEngine(), verbose=False)
    assert "pits" not in capturadas[0]
    assert "clave_clima" not in capturadas[0]
    # Sesion con pista "defecto" y sin max_pasos: la clave de clima es la
    # canónica de Mónaco y los pasos caen al valor v6 (18000).
    capturadas.clear()
    sondear_seleccion(
        np.zeros((3, 98)), n_heats=1,
        hiperparametros=Hiperparametros(
            sesion=HiperparametrosSesion(pista="defecto")),
        verbose=False)
    assert len(capturadas) == 1
    assert capturadas[0]["max_pasos"] == 18000
    assert capturadas[0]["tam_heat"] == 20
    assert capturadas[0]["clave_clima"] == "monaco"
    assert capturadas[0]["pista"].clave_pista == "monaco"


def test_sondear_rechaza_pista_desconocida():
    """Una sesion.pista que no corresponde a ninguna pista falla antes de evaluar."""
    from neuro_engine.hiperparametros import Hiperparametros, HiperparametrosSesion

    config = Hiperparametros(sesion=HiperparametrosSesion(pista="no-existe"))
    with pytest.raises(ValueError, match="Pista no reconocida"):
        sondear_seleccion(np.zeros((2, 98)), n_heats=1, max_pasos=12, tam_heat=5,
                          hiperparametros=config, verbose=False)


def test_sondear_con_hiperparametros_por_defecto_no_cambia_numeros():
    """Pasar un Hiperparametros con todo por defecto da los mismos números que None.

    Los defectos de pits y de sesión que la sonda aporta al evaluador deben
    coincidir con los que el evaluador ya usaba sin ellos; si no, la
    exportación v6 cambiaría al pasar la configuración completa.
    """
    from neuro_engine.hiperparametros import Hiperparametros

    rng = np.random.default_rng(7)
    poblacion = inicializar_poblacion(rng, 10, 98)
    args = dict(n_heats=2, max_pasos=12, tam_heat=5, verbose=False)
    a = sondear_seleccion(poblacion, **args)
    b = sondear_seleccion(poblacion, hiperparametros=Hiperparametros(), **args)
    for campo in ("aptitudes", "vueltas", "adelantamientos", "choques"):
        assert getattr(a, campo).tobytes() == getattr(b, campo).tobytes()
    assert a.orden.tolist() == b.orden.tolist()


def test_checkpoint_se_escribe_y_reanudar_no_reevalua(tmp_path, monkeypatch):
    """El checkpoint guarda el avance y reanudar no vuelve a evaluar nada."""
    from neuro_engine.sonda_seleccion import sondear_seleccion as sondear_real

    rng = np.random.default_rng(7)
    poblacion = inicializar_poblacion(rng, 10, 98)
    ruta = tmp_path / "sonda-checkpoint.npz"
    llamadas = {"n": 0}
    real = sonda_seleccion.evaluar_poblacion_heats

    def evaluar_contado(*args, **kwargs):
        """Cuenta las llamadas y delega en el evaluador real."""
        llamadas["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(sonda_seleccion, "evaluar_poblacion_heats", evaluar_contado)
    args = dict(n_heats=2, max_pasos=12, tam_heat=5, checkpoint=ruta, verbose=False)
    a = sondear_real(poblacion, **args)
    assert llamadas["n"] == 2
    assert ruta.is_file()
    assert (ruta.stat().st_mode & 0o777) == 0o644
    with np.load(ruta) as datos:
        assert int(datos["repeticiones_completadas"]) == 2
        assert int(datos["n_heats"]) == 2
        assert int(datos["max_pasos"]) == 12
        assert int(datos["tam_heat"]) == 5
        assert datos["semillas"].tolist() == [[42, 999, 0], [42, 999, 1]]
        np.testing.assert_array_equal(datos["aptitudes"], a.aptitudes)
    llamadas["n"] = 0
    b = sondear_real(poblacion, **args)
    assert llamadas["n"] == 0
    for campo in ("aptitudes", "vueltas", "adelantamientos", "choques"):
        assert getattr(a, campo).tobytes() == getattr(b, campo).tobytes()
    assert a.orden.tolist() == b.orden.tolist()


def test_reanudacion_tras_interrupcion_reproduce_el_resultado(tmp_path, monkeypatch):
    """Morir en la repetición 2 y reanudar da lo mismo que correr de una vez."""
    por_repeticion = [
        dict(aptitudes=np.array([100.0, 50.0]), vueltas=np.array([1, 0]),
             adelantamientos=np.array([3, 1]), choques=np.array([0, 2])),
        dict(aptitudes=np.array([200.0, 60.0]), vueltas=np.array([2, 1]),
             adelantamientos=np.array([5, 2]), choques=np.array([1, 0])),
        dict(aptitudes=np.array([150.0, 70.0]), vueltas=np.array([1, 1]),
             adelantamientos=np.array([4, 3]), choques=np.array([0, 1])),
    ]
    llamadas = {"n": 0, "morir": True}

    def evaluar_falso(poblacion, *, semilla_generacion, colisiones, max_pasos,
                      tam_heat, vueltas, adelantamientos, choques, **ajustes):
        """Devuelve la repetición que toca; en la primera pasada muere en la 2.ª."""
        repeticion = list(semilla_generacion.entropy)[2]
        if llamadas["morir"] and repeticion == 1:
            raise RuntimeError("interrupción simulada")
        llamadas["n"] += 1
        datos = por_repeticion[repeticion]
        vueltas[:] = datos["vueltas"]
        adelantamientos[:] = datos["adelantamientos"]
        choques[:] = datos["choques"]
        return datos["aptitudes"]

    monkeypatch.setattr(sonda_seleccion, "evaluar_poblacion_heats", evaluar_falso)
    poblacion = np.zeros((2, 98))
    ruta = tmp_path / "sonda-checkpoint.npz"
    args = dict(n_heats=3, max_pasos=12, tam_heat=5, checkpoint=ruta, verbose=False)
    with pytest.raises(RuntimeError, match="interrupción simulada"):
        sondear_seleccion(poblacion, **args)
    with np.load(ruta) as datos:
        assert int(datos["repeticiones_completadas"]) == 1
    llamadas["morir"] = False
    reanudado = sondear_seleccion(poblacion, **args)
    assert llamadas["n"] == 3  # 1 antes de morir + 2 al reanudar
    fresco = sondear_seleccion(poblacion, n_heats=3, max_pasos=12, tam_heat=5,
                               verbose=False)
    for campo in ("aptitudes", "vueltas", "adelantamientos", "choques"):
        assert getattr(reanudado, campo).tobytes() == getattr(fresco, campo).tobytes()
    assert reanudado.orden.tolist() == fresco.orden.tolist()


def test_checkpoint_incompatible_se_ignora_con_aviso(tmp_path, monkeypatch, capsys):
    """Un checkpoint de otra población o de otros parámetros se ignora con aviso."""
    from neuro_engine.sonda_seleccion import sondear_seleccion as sondear_real

    rng = np.random.default_rng(7)
    poblacion = inicializar_poblacion(rng, 10, 98)
    ruta = tmp_path / "sonda-checkpoint.npz"
    llamadas = {"n": 0}
    real = sonda_seleccion.evaluar_poblacion_heats

    def evaluar_contado(*args, **kwargs):
        """Cuenta las llamadas y delega en el evaluador real."""
        llamadas["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(sonda_seleccion, "evaluar_poblacion_heats", evaluar_contado)
    args = dict(n_heats=2, max_pasos=12, tam_heat=5, checkpoint=ruta, verbose=False)
    sondear_real(poblacion, **args)
    assert llamadas["n"] == 2
    # Otra población: el checkpoint no vale para ella.
    otra = inicializar_poblacion(np.random.default_rng(8), 10, 98)
    sondear_real(otra, **args)
    assert llamadas["n"] == 4
    # Otros parámetros: el checkpoint es de 12 pasos, no de 24.
    sondear_real(poblacion, n_heats=2, max_pasos=24, tam_heat=5,
                 checkpoint=ruta, verbose=False)
    assert llamadas["n"] == 6
    # Otra configuración del evaluador: mismos parámetros de repetición
    # pero distintos coeficientes; las repeticiones no se mezclan.
    from neuro_engine.hiperparametros import Hiperparametros, HiperparametrosEngine

    ruta_ajustes = tmp_path / "sonda-ajustes.npz"
    args_ajustes = dict(n_heats=2, max_pasos=12, tam_heat=5,
                        checkpoint=ruta_ajustes, verbose=False)
    sondear_real(poblacion, **args_ajustes)
    assert llamadas["n"] == 8
    sondear_real(
        poblacion,
        hiperparametros=Hiperparametros(
            engine=HiperparametrosEngine(coef_a=1.5)),
        **args_ajustes)
    assert llamadas["n"] == 10
    # Archivo corrupto: ni siquiera se puede leer.
    ruta.write_bytes(b"esto no es un npz")
    sondear_real(poblacion, **args)
    assert llamadas["n"] == 12
    # Versión de formato distinta: se rechaza con el número encontrado.
    np.savez(tmp_path / "viejo.npz", version=np.int64(99))
    sondear_real(poblacion, n_heats=2, max_pasos=12, tam_heat=5,
                 checkpoint=tmp_path / "viejo.npz", verbose=False)
    assert llamadas["n"] == 14
    salida = capsys.readouterr().out
    assert salida.count("Aviso: checkpoint de sonda ignorado") == 5
    assert "los ajustes del evaluador no coinciden" in salida
    assert "99" in salida


def test_progreso_imprime_repeticion_y_heat(capsys):
    """Con verbose se imprime una línea por repetición y por heat, con tiempos."""
    rng = np.random.default_rng(7)
    poblacion = inicializar_poblacion(rng, 10, 98)
    sondear_seleccion(poblacion, n_heats=2, max_pasos=12, tam_heat=5, verbose=True)
    salida = capsys.readouterr().out
    assert "Sonda v6 repetición 1/2" in salida
    assert "Sonda v6 repetición 2/2" in salida
    assert "heat 1/2" in salida
    assert "heat 2/2" in salida
    assert "completada en" in salida
    sondear_seleccion(poblacion, n_heats=1, max_pasos=12, tam_heat=5, verbose=False)
    salida_silencio = capsys.readouterr().out
    assert "repetición" not in salida_silencio
    assert "heat" not in salida_silencio
