import { useEffect, useState } from 'react'
import { fetchAuthenticatedBlobUrl } from '../api/client'

interface AuthenticatedImageProps {
  src: string
  alt: string
  className?: string
  testId?: string
}

export function AuthenticatedImage({
  src,
  alt,
  className = 'w-full rounded-lg border border-slate-200 object-contain',
  testId,
}: AuthenticatedImageProps) {
  const [blobUrl, setBlobUrl] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    let createdUrl: string | null = null
    setBlobUrl(null)
    setError(null)

    fetchAuthenticatedBlobUrl(src)
      .then((url) => {
        if (!active) {
          URL.revokeObjectURL(url)
          return
        }
        createdUrl = url
        setBlobUrl(url)
      })
      .catch((err: Error) => {
        if (active) {
          setError(err.message || 'Unable to load protected image.')
        }
      })

    return () => {
      active = false
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl)
      }
    }
  }, [src])

  if (error) {
    return (
      <div className="flex h-48 items-center justify-center rounded-lg border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700">
        {error}
      </div>
    )
  }

  if (!blobUrl) {
    return (
      <div className="flex h-48 items-center justify-center rounded-lg border border-slate-200 bg-slate-100 text-xs text-slate-500">
        Loading secured image...
      </div>
    )
  }

  return <img src={blobUrl} alt={alt} className={className} data-testid={testId} />
}
