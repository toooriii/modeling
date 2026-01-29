import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import curve_fit


class YoYoAnalysis:
    def __init__(self, physics):
        self.physics = physics

    def analyze_damped_oscillations(self, t, L, dLdt, theta, omega):
        """Анализ затухающих колебаний йо-йо"""
        results = {}

        # Основные параметры колебаний
        mean_L = np.mean(L)
        amplitude = (np.max(L) - np.min(L)) / 2
        results['mean_length'] = mean_L
        results['amplitude'] = amplitude

        # Находим пики для анализа затухания
        peaks, properties = find_peaks(L, distance=len(L) // 20, prominence=amplitude * 0.1)
        results['num_peaks'] = len(peaks)
        results['peak_indices'] = peaks

        if len(peaks) > 2:
            peak_times = t[peaks]
            peak_values = L[peaks]

            # Амплитуды пиков относительно среднего
            peak_amplitudes = np.abs(peak_values - mean_L)

            # Логарифмический декремент
            log_decrement = []
            for i in range(len(peaks) - 1):
                if peak_amplitudes[i] > 0 and peak_amplitudes[i + 1] > 0:
                    delta = np.log(peak_amplitudes[i] / peak_amplitudes[i + 1])
                    log_decrement.append(delta)

            if log_decrement:
                results['log_decrement_mean'] = np.mean(log_decrement)
                results['log_decrement_std'] = np.std(log_decrement)
                results['damping_ratio'] = results['log_decrement_mean'] / (2 * np.pi)

                # Коэффициент затухания (β)
                if len(peak_times) > 1:
                    time_diff = np.diff(peak_times)
                    avg_period = np.mean(time_diff)
                    results['avg_period'] = avg_period
                    results['avg_frequency'] = 1 / avg_period

                    # β = δ / T
                    results['damping_coefficient'] = results['log_decrement_mean'] / avg_period
                    results['relaxation_time'] = 1 / results['damping_coefficient']

            # Экспоненциальная аппроксимация
            def exp_decay(t, A, beta, C):
                return A * np.exp(-beta * t) + C

            try:
                # Аппроксимируем огибающую
                peak_times_relative = peak_times - peak_times[0]
                popt, pcov = curve_fit(exp_decay, peak_times_relative, peak_amplitudes,
                                       p0=[amplitude, 0.5, 0])
                results['exp_amplitude'] = popt[0]
                results['exp_beta'] = popt[1]
                results['exp_offset'] = popt[2]
                results['exp_R2'] = 1 - np.sum((peak_amplitudes - exp_decay(peak_times_relative, *popt)) ** 2) / np.sum(
                    (peak_amplitudes - np.mean(peak_amplitudes)) ** 2)
            except:
                pass

        # Анализ энергии
        kinetic_translational = 0.5 * self.physics.m * dLdt ** 2
        kinetic_rotational = 0.5 * self.physics.I * omega ** 2
        potential = self.physics.m * self.physics.g * (self.physics.L0 - L)
        total_energy = kinetic_translational + kinetic_rotational + potential

        # Потери энергии
        energy_loss = total_energy[0] - total_energy[-1]
        results['initial_energy'] = total_energy[0]
        results['final_energy'] = total_energy[-1]
        results['energy_loss'] = energy_loss
        results['energy_loss_percentage'] = (energy_loss / total_energy[0]) * 100 if total_energy[0] > 0 else 0

        # Анализ скоростей
        results['max_linear_speed'] = np.max(np.abs(dLdt))
        results['max_angular_speed'] = np.max(np.abs(omega))
        results['mean_angular_speed'] = np.mean(np.abs(omega))

        # Качество колебаний (добротность)
        if 'damping_coefficient' in results and 'avg_frequency' in results:
            Q = np.pi * results['avg_frequency'] / results['damping_coefficient']
            results['quality_factor'] = Q
            results['num_oscillations_to_decay'] = Q / np.pi  # Число колебаний до затухания в e раз

        return results

    def print_damped_analysis(self, results):
        """Вывод результатов анализа затухающих колебаний"""
        print("\n" + "=" * 60)
        print("АНАЛИЗ ЗАТУХАЮЩИХ КОЛЕБАНИЙ ЙО-ЙО")
        print("=" * 60)

        print(f"\nОСНОВНЫЕ ПАРАМЕТРЫ:")
        print(f"  Средняя длина нити: {results.get('mean_length', 0):.3f} м")
        print(f"  Амплитуда колебаний: {results.get('amplitude', 0):.3f} м")
        print(f"  Количество пиков: {results.get('num_peaks', 0)}")

        if 'avg_period' in results:
            print(f"\nПАРАМЕТРЫ КОЛЕБАНИЙ:")
            print(f"  Средний период: {results['avg_period']:.3f} с")
            print(f"  Частота: {results['avg_frequency']:.2f} Гц")

        if 'log_decrement_mean' in results:
            print(f"\nПАРАМЕТРЫ ЗАТУХАНИЯ:")
            print(
                f"  Логарифмический декремент: {results['log_decrement_mean']:.4f} ± {results.get('log_decrement_std', 0):.4f}")
            print(f"  Коэффициент затухания (β): {results.get('damping_coefficient', 0):.3f} 1/с")
            print(f"  Время релаксации (τ): {results.get('relaxation_time', 0):.2f} с")
            print(f"  Степень затухания (ζ): {results.get('damping_ratio', 0):.4f}")

        if 'quality_factor' in results:
            print(f"\nКАЧЕСТВО КОЛЕБАНИЙ:")
            print(f"  Добротность (Q): {results['quality_factor']:.1f}")
            print(f"  Число колебаний до затухания: {results.get('num_oscillations_to_decay', 0):.1f}")

        print(f"\nЭНЕРГЕТИЧЕСКИЕ ХАРАКТЕРИСТИКИ:")
        print(f"  Начальная энергия: {results.get('initial_energy', 0):.4f} Дж")
        print(f"  Конечная энергия: {results.get('final_energy', 0):.4f} Дж")
        print(f"  Потери энергии: {results.get('energy_loss', 0):.4f} Дж")
        print(f"  Процент потерь: {results.get('energy_loss_percentage', 0):.1f}%")

        print(f"\nСКОРОСТНЫЕ ХАРАКТЕРИСТИКИ:")
        print(f"  Макс. линейная скорость: {results.get('max_linear_speed', 0):.3f} м/с")
        print(f"  Макс. угловая скорость: {results.get('max_angular_speed', 0):.1f} рад/с")
        print(f"  Средняя угловая скорость: {results.get('mean_angular_speed', 0):.1f} рад/с")

        if 'exp_beta' in results:
            print(f"\nЭКСПОНЕНЦИАЛЬНАЯ АППРОКСИМАЦИЯ:")
            print(f"  Амплитуда A₀: {results['exp_amplitude']:.4f} м")
            print(f"  Коэффициент затухания β: {results['exp_beta']:.3f} 1/с")
            print(f"  Смещение C: {results['exp_offset']:.4f} м")
            print(f"  Коэффициент детерминации R²: {results['exp_R2']:.4f}")

        print("\n" + "=" * 60)

    def plot_damping_characteristics(self, t, L, results):
        """График характеристик затухания"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 1. Колебания с аппроксимацией
        ax1 = axes[0, 0]
        ax1.plot(t, L, 'b-', alpha=0.7, label='L(t)')

        if 'peak_indices' in results and len(results['peak_indices']) > 2:
            peaks = results['peak_indices']
            ax1.plot(t[peaks], L[peaks], 'ro', alpha=0.5, markersize=6, label='Пики')

            # Экспоненциальная аппроксимация
            if 'exp_beta' in results:
                t_fine = np.linspace(0, t[-1], 200)
                L_fit = results['exp_amplitude'] * np.exp(-results['exp_beta'] * t_fine) + results['exp_offset']
                ax1.plot(t_fine, L_fit, 'g--', linewidth=2, alpha=0.8,
                         label=f'exp(-{results["exp_beta"]:.3f}t)')

        ax1.set_xlabel('Время (с)')
        ax1.set_ylabel('Длина L (м)')
        ax1.set_title('Колебания с экспоненциальной аппроксимацией')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # 2. Логарифмический график амплитуд
        ax2 = axes[0, 1]
        if 'peak_indices' in results and len(results['peak_indices']) > 2:
            peaks = results['peak_indices']
            peak_times = t[peaks]
            peak_values = L[peaks]
            mean_L = np.mean(L)
            peak_amplitudes = np.abs(peak_values - mean_L)

            ax2.scatter(peak_times, np.log(peak_amplitudes + 1e-10),
                        color='green', s=40, alpha=0.7, label='Пики')

            # Линейная аппроксимация
            if len(peak_amplitudes) > 2:
                coeffs = np.polyfit(peak_times, np.log(peak_amplitudes + 1e-10), 1)
                linear_fit = np.polyval(coeffs, peak_times)
                ax2.plot(peak_times, linear_fit, 'r-', linewidth=2,
                         label=f'β = {-coeffs[0]:.3f} 1/с')

                ax2.legend()
                ax2.set_xlabel('Время (с)')
                ax2.set_ylabel('ln(A)')
                ax2.set_title('Логарифмический декремент')
                ax2.grid(True, alpha=0.3)

        # 3. Потери энергии
        ax3 = axes[1, 0]
        # Расчет энергии для графика
        kinetic = 0.5 * self.physics.m * np.gradient(L, t) ** 2
        potential = self.physics.m * self.physics.g * (self.physics.L0 - L)
        total_energy = kinetic + potential

        ax3.plot(t, total_energy, 'k-', linewidth=2, label='Полная энергия')

        # Экспоненциальная аппроксимация энергии
        if 'exp_beta' in results:
            E0 = total_energy[0]
            E_fit = E0 * np.exp(-2 * results['exp_beta'] * t)
            ax3.plot(t, E_fit, 'r--', alpha=0.7,
                     label=f'E₀·exp(-{2 * results["exp_beta"]:.3f}t)')

        ax3.set_xlabel('Время (с)')
        ax3.set_ylabel('Энергия (Дж)')
        ax3.set_title('Затухание энергии')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        # 4. Фазовая диаграмма
        ax4 = axes[1, 1]
        dLdt = np.gradient(L, t)
        ax4.plot(L, dLdt, 'purple', alpha=0.6)

        # Начальная и конечная точки
        ax4.scatter(L[0], dLdt[0], color='green', s=80, label='Начало', zorder=5)
        ax4.scatter(L[-1], dLdt[-1], color='red', s=80, label='Конец', zorder=5)

        ax4.set_xlabel('Длина L (м)')
        ax4.set_ylabel('Скорость dL/dt (м/с)')
        ax4.set_title('Фазовая траектория')
        ax4.grid(True, alpha=0.3)
        ax4.legend()

        plt.suptitle('Характеристики затухающих колебаний', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig