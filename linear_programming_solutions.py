"""
Решение задач линейного программирования
Задача 1: Оптимизация производства электроники
Задача 2: Оптимизация снабжения военных баз
"""

import numpy as np
from scipy.optimize import linprog
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch
from matplotlib.collections import PatchCollection

def solve_electronics_production():
    """
    Задача 1: Оптимизация производства электроники
    """
    print("=== Задача 1: Оптимизация производства электроники ===")

    # 1.1 Математическая модель
    print("\n1.1 Математическая модель:")
    print("a) Переменные решения:")
    print("   x₁ - количество смартфонов")
    print("   x₂ - количество планшетов")

    print("\n   b) Целевая функция:")
    print("   Максимизируем прибыль: P(x₁, x₂) = 8000x₁ + 12000x₂")

    print("\n   c) Ограничения:")
    print("   По процессорному времени: 2x₁ + 3x₂ ≤ 240")
    print("   По оперативной памяти: 4x₁ + 6x₂ ≤ 480")
    print("   По аккумуляторам: x₁ + 2x₂ ≤ 150")
    print("   Условия неотрицательности: x₁ ≥ 0, x₂ ≥ 0")

    # 1.2 Функция Лагранжа
    print("\n1.2 Функция Лагранжа:")
    print("Каноническая форма для минимизации:")
    print("   -P(x₁, x₂) = -8000x₁ - 12000x₂ → min")
    print("   Ограничения:")
    print("   2x₁ + 3x₂ - 240 ≤ 0")
    print("   4x₁ + 6x₂ - 480 ≤ 0")
    print("   x₁ + 2x₂ - 150 ≤ 0")

    print("\nФункция Лагранжа:")
    print("L(x, μ) = -8000x₁ - 12000x₂ + μ₁(2x₁ + 3x₂ - 240) + μ₂(4x₁ + 6x₂ - 480) + μ₃(x₁ + 2x₂ - 150)")

    print("\nЭкономический смысл множителей Лагранжа:")
    print("μ₁ - теневая цена процессорного времени (на сколько увеличится прибыль при добавлении 1 часа)")
    print("μ₂ - теневая цена оперативной памяти (на сколько увеличится прибыль при добавлении 1 ГБ)")
    print("μ₃ - теневая цена аккумуляторов (на сколько увеличится прибыль при добавлении 1 шт.)")

    # 1.3 Решение задачи на Python
    print("\n1.3 Решение задачи на Python:")

    # Целевая функция (для максимизации прибыли нужно минимизировать -P)
    c = [-8000, -12000]  # Коэффициенты для минимизации -P

    # Ограничения-неравенства A_ub @ x <= b_ub
    A_ub = [
        [2, 3],    # Процессорное время
        [4, 6],    # Оперативная память
        [1, 2]     # Аккумуляторы
    ]
    b_ub = [240, 480, 150]  # Общие запасы ресурсов

    # Границы переменных (x₁ >= 0, x₂ >= 0)
    bounds = [(0, None), (0, None)]

    # Решение задачи
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

    # Вывод результатов
    print(f"\nСтатус: {result.message}")
    print(f"Оптимальное количество смартфонов (x₁): {result.x[0]:.2f}")
    print(f"Оптимальное количество планшетов (x₂): {result.x[1]:.2f}")
    print(f"Максимальная прибыль: {-result.fun:.2f} руб.")

    # 1.4 Геометрическая визуализация
    print("\n1.4 Геометрическая визуализация:")
    fig, ax = plt.subplots(figsize=(10, 8))

    # Диапазон значений
    x1 = np.linspace(0, 150, 400)

    # Границы ограничений
    x2_constraint1 = (240 - 2*x1) / 3  # Процессорное время
    x2_constraint2 = (480 - 4*x1) / 6  # Память
    x2_constraint3 = (150 - x1) / 2     # Аккумуляторы

    # Построение прямых ограничений
    ax.plot(x1, x2_constraint1, label='Процессорное время: 2x₁ + 3x₂ ≤ 240', color='blue')
    ax.plot(x1, x2_constraint2, label='Оперативная память: 4x₁ + 6x₂ ≤ 480', color='green')
    ax.plot(x1, x2_constraint3, label='Аккумуляторы: x₁ + 2x₂ ≤ 150', color='red')

    # Закрашивание допустимой области
    # Находим вершины многогранника
    vertices = []
    # Пересечение ограничений 1 и 2
    x1_intersect_12 = np.linalg.solve([[2, 3], [4, 6]], [240, 480])[0]
    x2_intersect_12 = (240 - 2*x1_intersect_12) / 3
    vertices.append((x1_intersect_12, x2_intersect_12))

    # Пересечение ограничений 1 и 3
    x1_intersect_13 = np.linalg.solve([[2, 3], [1, 2]], [240, 150])[0]
    x2_intersect_13 = (240 - 2*x1_intersect_13) / 3
    vertices.append((x1_intersect_13, x2_intersect_13))

    # Пересечение ограничений 2 и 3
    x1_intersect_23 = np.linalg.solve([[4, 6], [1, 2]], [480, 150])[0]
    x2_intersect_23 = (480 - 4*x1_intersect_23) / 6
    vertices.append((x1_intersect_23, x2_intersect_23))

    # Добавляем точки на осях
    vertices.append((0, 0))
    vertices.append((75, 0))  # x₂=0 для ограничения 3
    vertices.append((0, 80))  # x₁=0 для ограничения 1

    # Сортируем вершины для построения многоугольника
    vertices = sorted(vertices, key=lambda v: (v[0], v[1]))

    # Создаем многоугольник допустимой области
    feasible_polygon = Polygon(vertices, closed=True, alpha=0.3, color='gray')
    ax.add_patch(feasible_polygon)

    # Оптимальная точка
    ax.scatter(result.x[0], result.x[1], color='purple', s=100, label=f'Оптимальное решение ({result.x[0]:.1f}, {result.x[1]:.1f})')

    # Линии уровня целевой функции (изопрофиты)
    profit_levels = [100000, 200000, 300000, 400000, 500000, 600000]
    for profit in profit_levels:
        # P = 8000x₁ + 12000x₂
        # x₂ = (P - 8000x₁) / 12000
        x2_level = (profit - 8000*x1) / 12000
        ax.plot(x1, x2_level, ':', alpha=0.3, color='orange', label=f'Прибыль {profit} руб.' if profit == profit_levels[-1] else "")

    ax.set_xlabel('x₁ (смартфоны)', fontsize=12)
    ax.set_ylabel('x₂ (планшеты)', fontsize=12)
    ax.set_title('Задача оптимизации производства: Геометрическое представление', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig('electronics_optimization.png')
    plt.close()

    # 1.5 Анализ результатов
    print("\n1.5 Анализ результатов:")
    print("a) Интерпретация решения:")
    print(f"   Следует производить {result.x[0]:.0f} смартфонов и {result.x[1]:.0f} планшетов")
    print(f"   Максимальная прибыль: {-result.fun:.0f} руб.")

    print("\n   b) Анализ использования ресурсов:")
    # Проверяем активные ограничения
    constraints = [
        ("Процессорное время", 2*result.x[0] + 3*result.x[1], 240),
        ("Оперативная память", 4*result.x[0] + 6*result.x[1], 480),
        ("Аккумуляторы", result.x[0] + 2*result.x[1], 150)
    ]

    for name, used, total in constraints:
        if abs(used - total) < 1e-6:
            print(f"   {name}: полностью использован ({used:.1f}/{total})")
        else:
            print(f"   {name}: не полностью использован ({used:.1f}/{total}, остаток: {total-used:.1f})")

    print("\n   c) Чувствительность решения:")
    # Анализ теневых цен (множители Лагранжа)
    print("   Теневые цены (множители Лагранжа):")
    print(f"   μ₁ (процессорное время): {result.shadow_prices[0]:.2f} руб./час")
    print(f"   μ₂ (оперативная память): {result.shadow_prices[1]:.2f} руб./ГБ")
    print(f"   μ₃ (аккумуляторы): {result.shadow_prices[2]:.2f} руб./шт.")

    # Влияние увеличения процессорного времени на 10 часов
    additional_profit = result.shadow_prices[0] * 10
    print(f"\n   При увеличении процессорного времени на 10 часов, прибыль увеличится на {additional_profit:.0f} руб.")

    # Наиболее дефицитный ресурс
    most_deficit = max(zip(['Процессорное время', 'Оперативная память', 'Аккумуляторы'], result.shadow_prices),
                      key=lambda x: x[1])
    print(f"   Наиболее дефицитный ресурс: {most_deficit[0]} (теневая цена: {most_deficit[1]:.2f} руб.)")

    return result

def solve_military_supply():
    """
    Задача 2: Оптимизация снабжения военных баз
    """
    print("\n\n=== Задача 2: Оптимизация снабжения военных баз ===")

    # 2.1 Математическая модель
    print("\n2.1 Математическая модель:")
    print("a) Переменные решения:")
    print("   x₁₁ - количество МТО со Склада 1 на Базу Альфа")
    print("   x₁₂ - количество МТО со Склада 1 на Базу Бета")
    print("   x₁₃ - количество МТО со Склада 1 на Базу Гамма")
    print("   x₂₁ - количество МТО со Склада 2 на Базу Альфа")
    print("   x₂₂ - количество МТО со Склада 2 на Базу Бета")
    print("   x₂₃ - количество МТО со Склада 2 на Базу Гамма")

    print("\n   b) Целевая функция:")
    print("   Минимизируем транспортные расходы:")
    print("   Z(x) = 8x₁₁ + 6x₁₂ + 10x₁₃ + 9x₂₁ + 7x₂₂ + 5x₂₃")

    print("\n   c) Ограничения:")
    print("   По запасам на складах:")
    print("   Склад 1: x₁₁ + x₁₂ + x₁₃ = 150")
    print("   Склад 2: x₂₁ + x₂₂ + x₂₃ = 250")
    print("   По потребностям баз:")
    print("   База Альфа: x₁₁ + x₂₁ = 120")
    print("   База Бета: x₁₂ + x₂₂ = 180")
    print("   База Гамма: x₁₃ + x₂₃ = 100")
    print("   Условия неотрицательности: x_ij ≥ 0 для всех i, j")

    # 2.2 Проверка сбалансированности задачи
    print("\n2.2 Проверка сбалансированности:")
    total_supply = 150 + 250
    total_demand = 120 + 180 + 100
    print(f"   Общий запас МТО на складах: {total_supply} тонн")
    print(f"   Общая потребность баз: {total_demand} тонн")
    print(f"   Задача {'сбалансирована' if total_supply == total_demand else 'несбалансирована'}")

    # 2.3 Подробный математический анализ
    print("\n2.3 Подробный математический анализ:")
    print("   Вектор переменных: x = [x₁₁, x₁₂, x₁₃, x₂₁, x₂₂, x₂₃]^T")
    print("   Вектор стоимостей: c = [8, 6, 10, 9, 7, 5]^T")

    print("\n   Матрица ограничений A_eq:")
    print("   [1, 1, 1, 0, 0, 0]  # Склад 1")
    print("   [0, 0, 0, 1, 1, 1]  # Склад 2")
    print("   [1, 0, 0, 1, 0, 0]  # База Альфа")
    print("   [0, 1, 0, 0, 1, 0]  # База Бета")
    print("   [0, 0, 1, 0, 0, 1]  # База Гамма")

    print("\n   Вектор правых частей b_eq: [150, 250, 120, 180, 100]^T")

    # 2.4 Решение задачи на Python
    print("\n2.4 Решение задачи на Python:")

    # Целевая функция: минимизировать транспортные расходы
    c = [8, 6, 10, 9, 7, 5]  # Вектор стоимостей

    # Ограничения-равенства A_eq @ x = b_eq
    A_eq = [
        [1, 1, 1, 0, 0, 0],  # Склад 1
        [0, 0, 0, 1, 1, 1],  # Склад 2
        [1, 0, 0, 1, 0, 0],  # База Альфа
        [0, 1, 0, 0, 1, 0],  # База Бета
        [0, 0, 1, 0, 0, 1]   # База Гамма
    ]
    b_eq = [150, 250, 120, 180, 100]  # Вектор правых частей

    # Границы переменных (все >= 0)
    bounds = [(0, None) for _ in range(6)]

    # Решение задачи
    result = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')

    # Вывод результатов
    print(f"\nСтатус: {result.message}")
    print("Оптимальный план перевозок:")
    print(f"  Склад 1 → База Альфа (x₁₁): {result.x[0]:.1f} тонн")
    print(f"  Склад 1 → База Бета (x₁₂): {result.x[1]:.1f} тонн")
    print(f"  Склад 1 → База Гамма (x₁₃): {result.x[2]:.1f} тонн")
    print(f"  Склад 2 → База Альфа (x₂₁): {result.x[3]:.1f} тонн")
    print(f"  Склад 2 → База Бета (x₂₂): {result.x[4]:.1f} тонн")
    print(f"  Склад 2 → База Гамма (x₂₃): {result.x[5]:.1f} тонн")
    print(f"Минимальная стоимость транспортировки: {result.fun:.1f} усл. ед.")

    # 2.5 Визуализация сетевой диаграммы
    print("\n2.5 Визуализация сетевой диаграммы:")
    fig, ax = plt.subplots(figsize=(14, 10))

    # Координаты узлов
    warehouses = {'Склад 1': (2, 8), 'Склад 2': (2, 3)}
    bases = {'Альфа': (10, 10), 'Бета': (10, 5.5), 'Гамма': (10, 1)}

    # Рисуем склады (прямоугольники)
    for name, (x, y) in warehouses.items():
        box = FancyBboxPatch((x-1, y-0.5), 2, 1, boxstyle="round,pad=0.1",
                            fc='lightblue', ec='darkblue', lw=2)
        ax.add_patch(box)
        ax.text(x, y, name, ha='center', va='center', fontsize=12, fontweight='bold')

    # Рисуем базы (прямоугольники)
    for name, (x, y) in bases.items():
        box = FancyBboxPatch((x-1, y-0.5), 2, 1, boxstyle="round,pad=0.1",
                            fc='lightgreen', ec='darkgreen', lw=2)
        ax.add_patch(box)
        ax.text(x, y, f'База {name}', ha='center', va='center', fontsize=12, fontweight='bold')

    # Оптимальные потоки
    flows = [
        ('Склад 1', 'Альфа', result.x[0], 8),
        ('Склад 1', 'Бета', result.x[1], 6),
        ('Склад 1', 'Гамма', result.x[2], 10),
        ('Склад 2', 'Альфа', result.x[3], 9),
        ('Склад 2', 'Бета', result.x[4], 7),
        ('Склад 2', 'Гамма', result.x[5], 5)
    ]

    # Рисуем потоки (стрелки)
    for warehouse, base, amount, cost in flows:
        if amount > 0:  # Только ненулевые потоки
            start_pos = warehouses[warehouse]
            end_pos = bases[base]

            # Толщина стрелки пропорциональна объёму
            arrow_width = max(0.5, amount / 50)

            arrow = FancyArrowPatch(start_pos, end_pos,
                                  arrowstyle='->', mutation_scale=20,
                                  lw=arrow_width, color='purple',
                                  connectionstyle='arc3,rad=0.1')
            ax.add_patch(arrow)

            # Подпись объёма и стоимости
            mid_x = (start_pos[0] + end_pos[0]) / 2
            mid_y = (start_pos[1] + end_pos[1]) / 2
            ax.text(mid_x, mid_y, f'{amount:.0f}т\n{cost}у.е.',
                   ha='center', va='center',
                   bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Оптимальный план снабжения военных баз', fontsize=16, fontweight='bold')
    plt.savefig('military_supply_network.png')
    plt.close()

    # 2.6 Анализ результатов
    print("\n2.6 Анализ результатов:")
    print("a) Интерпретация решения:")
    used_routes = [f"{w} → {b}" for w, b, amt, _ in flows if amt > 0.1]
    unused_routes = [f"{w} → {b}" for w, b, amt, _ in flows if amt < 0.1]
    print(f"   Используемые маршруты: {', '.join(used_routes)}")
    print(f"   Неиспользуемые маршруты: {', '.join(unused_routes)}")
    print(f"   Минимальная общая стоимость: {result.fun:.1f} усл. ед.")

    print("\n   b) Военно-логистический анализ:")
    # Проверяем удовлетворение потребностей баз
    base_demand = {
        'Альфа': result.x[0] + result.x[3],
        'Бета': result.x[1] + result.x[4],
        'Гамма': result.x[2] + result.x[5]
    }

    for base, received in base_demand.items():
        required = 120 if base == 'Альфа' else 180 if base == 'Бета' else 100
        print(f"   База {base}: получила {received:.1f}/{required} тонн - {'полностью' if abs(received - required) < 1e-6 else 'не полностью'}")

    # Проверяем разгрузку складов
    warehouse_supply = {
        'Склад 1': result.x[0] + result.x[1] + result.x[2],
        'Склад 2': result.x[3] + result.x[4] + result.x[5]
    }

    for warehouse, shipped in warehouse_supply.items():
        capacity = 150 if warehouse == 'Склад 1' else 250
        print(f"   {warehouse}: отгружено {shipped:.1f}/{capacity} тонн - {'полностью' if abs(shipped - capacity) < 1e-6 else 'не полностью'}")

    # Основные поставщики для каждой базы
    print("\n   Основные поставщики для баз:")
    for base in ['Альфа', 'Бета', 'Гамма']:
        w1_amount = result.x[0] if base == 'Альфа' else result.x[1] if base == 'Бета' else result.x[2]
        w2_amount = result.x[3] if base == 'Альфа' else result.x[4] if base == 'Бета' else result.x[5]

        if w1_amount > w2_amount:
            print(f"   База {base}: основной поставщик - Склад 1 ({w1_amount:.1f} тонн)")
        else:
            print(f"   База {base}: основной поставщик - Склад 2 ({w2_amount:.1f} тонн)")

    print("\n   c) Анализ устойчивости:")
    print("   Если стоимость маршрута 'Склад 2 → База Гамма' увеличится до 8 усл. ед.,")
    print("   то оптимальный план может измениться, так как текущая стоимость 5 усл. ед.")
    print("   является одной из самых низких, и увеличение сделает маршрут менее привлекательным.")

    print("\n   Если потребность Базы Альфа увеличится на 20 тонн (до 140 тонн),")
    print("   задача станет несбалансированной (общий спрос 420 > предложение 400),")
    print("   и потребуется либо увеличение запасов, либо невозможно будет удовлетворить все потребности.")

    return result

def main():
    """Основная функция для решения обеих задач"""
    print("Решение задач линейного программирования")
    print("=" * 50)

    # Решаем первую задачу
    electronics_result = solve_electronics_production()

    # Решаем вторую задачу
    military_result = solve_military_supply()

    print("\n\n=== ОБЩИЕ ВЫВОДЫ ===")
    print("1. Методы линейного программирования успешно применены для решения задач из разных областей:")
    print("   - Оптимизация бизнес-процессов (производство электроники)")
    print("   - Военная логистика (снабжение баз)")
    print("2. В обеих задачах найдены оптимальные решения с максимальной прибылью и минимальными затратами.")
    print("3. Визуализация помогает понять структуру решений и ограничения.")
    print("4. Анализ чувствительности показывает, какие ресурсы являются наиболее критическими.")
    print("5. Линейное программирование - мощный инструмент для оптимизации в различных сферах.")

if __name__ == "__main__":
    main()
