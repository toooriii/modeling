import numpy as np
from physics import YoYoPhysics
from analysis import YoYoAnalysis
from visualization import YoYoVisualizer
import matplotlib.pyplot as plt


def main():
    print("Йо-Йо: Моделирование затухающих колебаний")
    print("=" * 60)
    print("Исследование экспоненциального затухания колебаний с трением\n")

    # Инициализация с параметрами для затухающих колебаний
    yoyo_physics = YoYoPhysics(
        mass=0.1,  # 100 грамм
        radius=0.03,  # 3 см радиус
        axle_radius=0.005,  # 5 мм ось
        string_length=0.5,  # 50 см нить
        friction_coeff=0.01,  # Среднее трение для явного затухания
        air_resistance=0.002  # Добавляем сопротивление воздуха
    )

    analysis = YoYoAnalysis(yoyo_physics)
    visualizer = YoYoVisualizer(yoyo_physics)

    print("\n1. СИМУЛЯЦИЯ ЗАТУХАЮЩИХ КОЛЕБАНИЙ")
    print("-" * 40)

    # Начальные условия для затухающих колебаний
    # L = 0.2 м (средняя длина), dLdt = 0, theta = 0, omega = 40 рад/с (начальное вращение)
    initial_conditions = [0.2, 0.0, 0.0, 40.0]

    # Время моделирования - достаточно для наблюдения затухания
    t_span = [0, 8.0]
    t_eval = np.linspace(0, 8.0, 800)  # Больше точек для гладких графиков

    print("Параметры моделирования:")
    print(f"  Масса: {yoyo_physics.m} кг")
    print(f"  Радиус: {yoyo_physics.R} м")
    print(f"  Длина нити: {yoyo_physics.L0} м")
    print(f"  Трение: {yoyo_physics.friction}")
    print(f"  Сопротивление воздуха: {yoyo_physics.air_resistance}")
    print(f"  Коэффициент затухания β: {yoyo_physics.beta:.3f} 1/с")
    print(f"  Время релаксации τ: {1 / yoyo_physics.beta:.2f} с")

    print("\nЗапуск моделирования...")
    sol = yoyo_physics.simulate(initial_conditions, t_span, t_eval)

    t = sol.t
    L, dLdt, theta, omega = sol.y

    print(f"\nРезультаты моделирования:")
    print(f"  Время: {t[-1]:.1f} с")
    print(f"  Диапазон длины: {min(L):.3f} - {max(L):.3f} м")
    print(f"  Средняя длина: {np.mean(L):.3f} м")
    print(f"  Амплитуда: {(max(L) - min(L)) / 2:.3f} м")
    print(f"  Угловая скорость: {min(omega):.1f} - {max(omega):.1f} рад/с")

    # Расчет энергии
    print("\n2. РАСЧЕТ ЭНЕРГИИ")
    print("-" * 40)
    energy_data = yoyo_physics.calculate_energy(t, L, dLdt, theta, omega)

    initial_energy = energy_data['total'][0]
    final_energy = energy_data['total'][-1]
    energy_loss_pct = (initial_energy - final_energy) / initial_energy * 100

    print(f"  Начальная энергия: {initial_energy:.4f} Дж")
    print(f"  Конечная энергия: {final_energy:.4f} Дж")
    print(f"  Потери энергии: {energy_loss_pct:.1f}%")

    # Анализ затухающих колебаний
    print("\n3. АНАЛИЗ ЗАТУХАЮЩИХ КОЛЕБАНИЙ")
    print("-" * 40)
    results = analysis.analyze_damped_oscillations(t, L, dLdt, theta, omega)
    analysis.print_damped_analysis(results)

    # Графики
    print("\n4. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
    print("-" * 40)

    print("а) Основной график затухающих колебаний...")
    fig1 = visualizer.plot_single_damped_oscillation(t, L, dLdt, theta, omega, energy_data)
    plt.savefig('yoyo_damped_oscillations_main.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("б) Полный анализ затухающих колебаний...")
    fig2 = visualizer.plot_complete_damped_analysis(t, L, dLdt, theta, omega, energy_data)
    plt.savefig('yoyo_damped_analysis_full.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("в) Характеристики затухания...")
    fig3 = analysis.plot_damping_characteristics(t, L, results)
    plt.savefig('yoyo_damping_characteristics.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Анимация
    print("\n5. СОЗДАНИЕ АНИМАЦИИ")
    print("-" * 40)
    print("Создание анимации затухающих колебаний...")
    anim = visualizer.create_damped_animation(t, L, theta, omega, 'yoyo_damped_oscillations.gif')

    print("\n" + "=" * 60)
    print("МОДЕЛИРОВАНИЕ ЗАВЕРШЕНО!")
    print("=" * 60)
    print("\nСозданы файлы:")
    print("  1. yoyo_damped_oscillations_main.png - Основной график")
    print("  2. yoyo_damped_analysis_full.png     - Полный анализ")
    print("  3. yoyo_damping_characteristics.png  - Характеристики")
    print("  4. yoyo_damped_oscillations.gif      - Анимация")
    print("\nКлючевые выводы:")
    print("  • Наблюдается экспоненциальное затухание амплитуды")
    print(f"  • Коэффициент затухания β ≈ {results.get('exp_beta', yoyo_physics.beta):.3f} 1/с")
    print(f"  • Время релаксации τ ≈ {results.get('relaxation_time', 1 / yoyo_physics.beta):.2f} с")
    print(f"  • Добротность системы Q ≈ {results.get('quality_factor', 0):.1f}")
    print("  • Энергия диссипирует преимущественно из-за трения в оси")


if __name__ == "__main__":
    main()