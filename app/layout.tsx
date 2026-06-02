import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'Titanic Survival Predictor — TensorFlow.js',
  description: 'Binary Classification · TensorFlow.js · Real-time Training',
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
