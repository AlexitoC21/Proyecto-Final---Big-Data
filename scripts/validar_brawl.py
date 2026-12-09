#!/usr/bin/env python3
"""Audita orden y trofeos sin cargar todo el JSONL en memoria."""
import argparse
import json
from collections import Counter, deque
from datetime import datetime
from pathlib import Path


def entero(x):
    return type(x) is int


def leer_registro(linea):
    obj = json.loads(linea)
    b = obj['battle']
    jugadores = b['players']
    if not isinstance(jugadores, list) or len(jugadores) != 10:
        raise ValueError('Se esperaban 10 participantes')
    tags = [p['tag'] for p in jugadores]
    if any(not isinstance(t, str) or not t for t in tags) or len(set(tags)) != 10:
        raise ValueError('Tags inválidos o repetidos')
    rank = b['rank']
    if not entero(rank) or not 1 <= rank <= 10:
        raise ValueError('Rank inválido')
    cambio = b.get('trophyChange')
    fecha = datetime.strptime(obj['battleTime'], '%Y%m%dT%H%M%S.%fZ')
    mapa = obj['event']['id']
    if b.get('mode') != 'soloShowdown':
        raise ValueError('Modo distinto de soloShowdown')
    datos = {}
    for pos, p in enumerate(jugadores, 1):
        br = p['brawler']
        datos[p['tag']] = (pos, br['id'], br.get('trophies'))
    return {'fecha': fecha, 'clave': (fecha, mapa, tuple(sorted(tags))),
            'tags': set(tags), 'datos': datos, 'rank': rank, 'cambio': cambio}


def auditar(ruta, tag_fijo=None, max_gap=15):
    c = Counter()
    ranks = Counter()
    tags_inferidos = Counter()
    ventana = deque(maxlen=3)
    anterior = None
    ejemplos_orden = []
    ejemplos_trofeos = []

    def verificar(reg, tag, numero):
        nonlocal anterior
        c['orden_evaluados'] += 1
        tags_inferidos[tag] += 1
        pos, _, _ = reg['datos'][tag]
        ok = pos == reg['rank']
        c['orden_coinciden' if ok else 'orden_no_coinciden'] += 1
        ranks[(reg['rank'], ok)] += 1
        if not ok and len(ejemplos_orden) < 5:
            ejemplos_orden.append({'linea': numero, 'rank': reg['rank'], 'posicion': pos})

        # Solo registros adyacentes, del mismo historial inferido/indicado.
        if anterior is not None:
            viejo_num, viejo_tag, viejo = anterior
            if numero == viejo_num + 1 and tag == viejo_tag:
                a, b = sorted((viejo, reg), key=lambda r: r['fecha'])
                gap = (b['fecha'] - a['fecha']).total_seconds()
                _, id_a, t_a = a['datos'][tag]
                _, id_b, t_b = b['datos'][tag]
                d_a, d_b = a['cambio'], b['cambio']
                if gap <= 0 or gap > max_gap * 60 or a['clave'] == b['clave']:
                    c['pares_descartados_fecha'] += 1
                elif id_a != id_b:
                    c['pares_descartados_brawler'] += 1
                elif not all(entero(x) for x in (t_a, t_b, d_a, d_b)):
                    c['pares_descartados_datos'] += 1
                else:
                    diferencia = t_b - t_a
                    antes = diferencia == d_a
                    despues = diferencia == d_b
                    resultado = ('ambas' if antes and despues else
                                 'solo_antes' if antes else
                                 'solo_despues' if despues else 'ninguna')
                    c['pares_evaluados'] += 1
                    c[resultado] += 1
                    if resultado in ('solo_antes', 'solo_despues') and len(ejemplos_trofeos) < 8:
                        ejemplos_trofeos.append({'lineas': [viejo_num, numero],
                            'trofeos_anterior': t_a, 'trofeos_siguiente': t_b,
                            'cambio_anterior': d_a, 'cambio_siguiente': d_b,
                            'diferencia': diferencia, 'resultado': resultado})
        anterior = (numero, tag, reg)

    with open(ruta, encoding='utf-8-sig') as archivo:
        for numero, linea in enumerate(archivo, 1):
            if not linea.strip():
                c['lineas_vacias'] += 1
                ventana.clear()
                anterior = None
                continue
            c['registros'] += 1
            try:
                reg = leer_registro(linea)
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                c['invalidos'] += 1
                ventana.clear()
                anterior = None
                continue
            c['validos'] += 1
            if tag_fijo:
                if tag_fijo in reg['tags']:
                    verificar(reg, tag_fijo, numero)
                else:
                    c['sin_tag_fijo'] += 1
                    anterior = None
                continue
            ventana.append((numero, reg))
            if len(ventana) < 3:
                continue
            (_, a), (medio_num, medio), (_, b) = ventana
            # Independiente de rank: intersección de tres partidas distintas.
            if len({a['clave'], medio['clave'], b['clave']}) != 3:
                c['ventanas_duplicadas'] += 1
                anterior = None
                continue
            comunes = a['tags'] & medio['tags'] & b['tags']
            if len(comunes) != 1:
                c['ventanas_ambiguas'] += 1
                anterior = None
                continue
            verificar(medio, next(iter(comunes)), medio_num)

    n = c['orden_evaluados']
    p = c['pares_evaluados']
    def porcentaje(x, total):
        return round(100 * x / total, 2) if total else None
    reporte = {
        'archivo': str(ruta), 'modo': 'tag fijo' if tag_fijo else 'inferencia por ventanas de 3',
        'max_gap_min': max_gap,
        'registros': {k: c[k] for k in ('registros','validos','invalidos','lineas_vacias')},
        'orden': {'evaluados': n, 'no_evaluados_validos': c['validos'] - n,
                  'coinciden': c['orden_coinciden'], 'no_coinciden': c['orden_no_coinciden'],
                  'porcentaje_coincidencia': porcentaje(c['orden_coinciden'], n),
                  'cobertura_porcentaje': porcentaje(n, c['validos']),
                  'tags_distintos_evaluados': len(tags_inferidos),
                  'por_rank': {str(i): {'coinciden': ranks[(i, True)], 'no_coinciden': ranks[(i, False)]} for i in range(1,11)},
                  'ejemplos_discrepancias': ejemplos_orden},
        'trofeos': {'pares_evaluados': p,
                    **{k: c[k] for k in ('solo_antes','solo_despues','ambas','ninguna')},
                    'porcentaje_antes_exclusivo': porcentaje(c['solo_antes'], p),
                    'porcentaje_despues_exclusivo': porcentaje(c['solo_despues'], p),
                    'ejemplos': ejemplos_trofeos},
        'descartes': {k: c[k] for k in ('ventanas_duplicadas','ventanas_ambiguas','sin_tag_fijo','pares_descartados_fecha','pares_descartados_brawler','pares_descartados_datos')}
    }
    return reporte


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archivo', type=Path)
    parser.add_argument('--tag', help='Solo si todo el archivo proviene del historial de ese jugador')
    parser.add_argument('--max-gap-min', type=float, default=15)
    parser.add_argument('--salida', type=Path, default=Path('validacion_brawl.json'))
    args = parser.parse_args()
    if args.max_gap_min <= 0:
        parser.error('--max-gap-min debe ser positivo')
    reporte = auditar(args.archivo, args.tag, args.max_gap_min)
    texto = json.dumps(reporte, ensure_ascii=False, indent=2)
    print(texto)
    args.salida.write_text(texto + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
