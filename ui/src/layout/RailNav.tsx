import { NavLink } from 'react-router-dom'
import { CircleDot, Cpu, Languages, Moon, ScrollText, Settings, Sun } from 'lucide-react'
import type { ComponentType } from 'react'
import { useTranslation } from 'react-i18next'
import { cn } from '@/lib/utils'
import { useTheme } from '@/lib/theme'

const ITEMS: { to: string; key: string; icon: ComponentType<{ size?: number | string; color?: string }> }[] = [
  { to: '/control', key: 'control', icon: CircleDot },
  { to: '/devices', key: 'devices', icon: Cpu },
  { to: '/settings', key: 'settings', icon: Settings },
  { to: '/logs', key: 'logs', icon: ScrollText },
]

const railItemClass =
  'flex w-[3.75rem] flex-col items-center gap-1 rounded-[0.6875rem] py-[0.5625rem] no-underline transition-colors hover:bg-[#222c3a] cursor-pointer'

export function RailNav() {
  const { t, i18n } = useTranslation()
  const { theme, toggleTheme } = useTheme()
  const toDark = theme === 'light'
  const ThemeIcon = toDark ? Moon : Sun
  const isEn = i18n.language.startsWith('en')

  return (
    <nav className="flex w-20 flex-none flex-col items-center gap-1.5 bg-[var(--rail-bg)] px-0 pt-3.5 pb-3" aria-label="Main">
      <div className="mb-3 text-[0.65rem] font-bold tracking-widest text-white">LA</div>
      {ITEMS.map((item) => {
        const Icon = item.icon
        return (
          <NavLink
            key={item.to}
            to={item.to}
            className={({ isActive }) => cn(railItemClass, isActive && 'bg-[#2a3444] hover:bg-[#2a3444]')}
          >
            {({ isActive }) => (
              <>
                <Icon size="1.25rem" color={isActive ? '#fff' : '#8b97a6'} />
                <span className={cn('text-center text-[0.65625rem] leading-tight font-semibold', isActive ? 'text-white' : 'text-[#8b97a6]')}>
                  {t(`nav.${item.key}`)}
                </span>
              </>
            )}
          </NavLink>
        )
      })}
      <div className="flex-1" />
      <button
        type="button"
        onClick={toggleTheme}
        title={toDark ? t('nav.themeToDark') : t('nav.themeToLight')}
        aria-label={toDark ? t('nav.themeToDark') : t('nav.themeToLight')}
        className={railItemClass}
      >
        <ThemeIcon size="1.25rem" color="#8b97a6" />
        <span className="text-center text-[0.65625rem] leading-tight font-semibold text-[#8b97a6]">
          {toDark ? t('nav.themeDark') : t('nav.themeLight')}
        </span>
      </button>
      <button
        type="button"
        onClick={() => void i18n.changeLanguage(isEn ? 'zh' : 'en')}
        title={t('nav.switchLang')}
        aria-label={t('nav.switchLang')}
        className={railItemClass}
      >
        <Languages size="1.25rem" color="#8b97a6" />
        <span className="text-center text-[0.65625rem] leading-tight font-semibold text-[#8b97a6]">{t('nav.langLabel')}</span>
      </button>
    </nav>
  )
}
