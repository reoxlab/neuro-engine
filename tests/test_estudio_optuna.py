"""Pruebas del estudio con pilotos mínimos y almacenamiento temporal."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
import json
import os
from stat import S_IMODE

import numpy as np
import pytest

from neuro_engine.hiperparametros import Hiperparametros

optuna = pytest.importorskip("optuna")

from neuro_engine import estudio_optuna as estudio


@pytest.fixture
def umask_0002():
    """Fija umask 0002 durante el test y lo restaura después.

    Con ese umask, un archivo creado sin chmod explícito quedaría en
    0664: el modo 0644 solo se consigue con el fix, no regalado por
    el umask del entorno.
    """
    anterior = os.umask(0o002)
    try:
        yield
    finally:
        os.umask(anterior)


@pytest.mark.parametrize("fase", (1, 2))
def test_sugerencias_en_dominios(fase):
    """Verifica las sugerencias de la fase y la distribución fija de sigma_fin."""
    base = Hiperparametros()
    busqueda = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
    if fase == 1:
        busqueda.enqueue_trial({"sigma_ini": 0.10, "sigma_fin": 0.15})
    trial = busqueda.ask()
    config = estudio._sugerir(trial, fase, base, piloto=False)
    for grupo in fields(base):
        original = getattr(base, grupo.name)
        sugerido = getattr(config, grupo.name)
        for campo in fields(original):
            valor = getattr(sugerido, campo.name)
            if campo.metadata.get("fase") != fase:
                assert valor == getattr(original, campo.name)
                continue
            dominio = campo.metadata["optuna"]
            if campo.metadata["opciones"]:
                assert valor in dominio
            else:
                assert dominio[0] <= valor <= dominio[1]
    assert config.engine.sigma_fin <= config.engine.sigma_ini
    if fase == 1:
        assert trial.distributions["sigma_fin"] == optuna.distributions.FloatDistribution(0.01, 0.15)
        assert trial.params["sigma_fin"] == 0.15
        assert config.engine.sigma_fin == config.engine.sigma_ini == 0.10


def test_piloto_fase_2_hereda_fase_1(tmp_path, monkeypatch, capsys, umask_0002):
    """Ejecuta un trial ligero por fase y compara la herencia en los JSON temporales."""
    siembra = tmp_path / "siembra.npz"
    siembra.touch()

    def ejecutor(max_workers, mp_context):
        """Devuelve un ejecutor local con max_workers e ignora el contexto de procesos."""
        return ThreadPoolExecutor(max_workers=max_workers)

    def evaluar(config, fase, semillas, piloto, ruta):
        """Devuelve un objetivo sintético para la config y verifica datos del piloto."""
        assert piloto and semillas == (42,) and ruta == siembra
        assert fase in (1, 2)
        return {"objetivo": config.engine.p_mut, "duracion_s": 0.0}

    monkeypatch.setattr(estudio, "ProcessPoolExecutor", ejecutor)
    monkeypatch.setattr(estudio, "_evaluar", evaluar)
    args = ["--piloto", "--salida", str(tmp_path), "--genomas-v4", str(siembra)]
    with pytest.raises(SystemExit, match="2"):
        estudio.main([*args, "--fase", "2"])
    assert "requiere un trial completado de fase 1" in capsys.readouterr().err

    assert estudio.main([*args, "--fase", "1"]) == 0
    assert estudio.main([*args, "--fase", "2"]) == 0
    fase_1 = tmp_path / "trials" / "piloto-fase-1-0000.json"
    fase_2 = tmp_path / "trials" / "piloto-fase-2-0000.json"
    preset = tmp_path / "piloto-mejores.json"
    origen = json.loads(fase_1.read_text())["hiperparametros"]["engine"]
    ganador = json.loads(preset.read_text())
    heredado = ganador["hiperparametros"]["engine"]
    for campo in fields(Hiperparametros().engine):
        if campo.metadata.get("fase") == 1:
            assert heredado[campo.name] == origen[campo.name]
    assert ganador == json.loads(fase_2.read_text())
    for ruta in (fase_1, fase_2, preset):
        assert S_IMODE(ruta.stat().st_mode) == 0o644


def test_informe_atomico_modo_0644(tmp_path, umask_0002):
    """Comprueba que _escribir_informe deja informe.md en modo 0644.

    Con umask 0002 el informe sin chmod quedaría en 0664, así que el
    test falla sin el fix. Además no debe quedar ningún temporal
    huérfano: el reemplazo fue atómico.
    """
    busqueda = optuna.create_study(direction="maximize")
    busqueda.add_trial(optuna.trial.create_trial(value=1.0))
    candidato = {"trial": 0, "hiperparametros": Hiperparametros().a_dict(),
                 "objetivo": 1.0,
                 "confirmacion": {"media_pistas": 10.0,
                                  "pistas": {"monaco": {"finalistas": 1,
                                                        "aptitud_media": 10.0,
                                                        "mejor_aptitud": 20.0}}}}
    estudio._escribir_informe(busqueda, tmp_path, [candidato], candidato)
    ruta = tmp_path / "informe.md"
    assert ruta.is_file()
    assert S_IMODE(ruta.stat().st_mode) == 0o644
    assert not list(tmp_path.glob("tmp*"))
    assert "El trial 0 obtuvo la mayor aptitud media" in ruta.read_text()


def test_confirmacion_exige_12_trials_y_publica_ganador(tmp_path, monkeypatch, umask_0002):
    """Confirma 12 candidatos sintéticos y comprueba el preset elegido por pista."""
    busqueda = optuna.create_study(direction="maximize")
    for numero in range(12):
        config = Hiperparametros().a_dict()
        config["engine"]["coef_b"] = numero
        registro = {"trial": numero, "hiperparametros": config, "objetivo": numero}
        busqueda.add_trial(optuna.trial.create_trial(
            value=numero, user_attrs={"resultado": registro},
        ))
        if numero == 10:
            with pytest.raises(ValueError, match="12 trials completos"):
                estudio._confirmar(busqueda, tmp_path, tmp_path / "siembra.npz")

    def correr_etapas(config, semilla, etapas, ruta):
        """Codifica coef_b en una población mínima y devuelve métricas simuladas."""
        return np.array([[config.engine.coef_b]]), None, []

    def evaluar_heats(poblacion, *, vueltas, **ajustes):
        """Registra una vuelta y devuelve aptitud inversa al coef_b codificado."""
        vueltas[:] = 1
        return 20 - poblacion[:, 0]

    monkeypatch.setattr(estudio, "_correr_etapas", correr_etapas)
    monkeypatch.setattr(estudio, "evaluar_poblacion_heats", evaluar_heats)
    estudio._confirmar(busqueda, tmp_path, tmp_path / "siembra.npz")
    preset = tmp_path / "mejores-optuna.json"
    ganador = json.loads(preset.read_text())
    assert ganador["trial"] == 9
    assert ganador["confirmacion"]["media_pistas"] == 11
    assert ganador == json.loads((tmp_path / "trials" / "confirmacion-0009.json").read_text())
    assert "El trial 9 obtuvo" in (tmp_path / "informe.md").read_text()
    for ruta in (preset, *(tmp_path / "trials").glob("*.json")):
        assert S_IMODE(ruta.stat().st_mode) == 0o644
