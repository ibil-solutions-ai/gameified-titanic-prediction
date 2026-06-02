'use client'

import dynamic from 'next/dynamic'

const TitanicPredictor = dynamic(() => import('@/components/TitanicPredictor'), {
  ssr: false,
  loading: () => (
    <div style={{
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      minHeight: '100vh', color: '#9fa8da', fontSize: 16,
    }}>
      Loading ML Engine…
    </div>
  ),
})

export default function Page() {
  return <TitanicPredictor />
}
