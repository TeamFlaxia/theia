export type IconName =
  | 'plus'
  | 'send'
  | 'stop'
  | 'sparkles'
  | 'panel'
  | 'close'
  | 'trash'
  | 'menu'
  | 'message'
  | 'activity'
  | 'cpu'
  | 'check'
  | 'chevronDown'
  | 'paperclip'
  | 'edit'
  | 'sliders'
  | 'external'
  | 'user'
  | 'globe';

export const ICON_PATHS: Record<IconName, string[]> = {
  plus: ['M12 5v14', 'M5 12h14'],
  send: ['M22 2 11 13', 'M22 2 15 22 11 13 2 9 22 2'],
  stop: ['M7 7h10v10H7z'],
  sparkles: [
    'M12 3l1.8 4.4L18.2 9.2 13.8 11 12 15.4 10.2 11 5.8 9.2 10.2 7.4 12 3z',
    'M18.5 15.5l.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8.8-2z',
  ],
  panel: ['M4 4h16v16H4z', 'M15 4v16'],
  close: ['M6 6l12 12', 'M18 6L6 18'],
  trash: ['M4 7h16', 'M10 11v6', 'M14 11v6', 'M6 7l1 12h10l1-12', 'M9 7V4h6v3'],
  menu: ['M4 7h16', 'M4 12h16', 'M4 17h16'],
  message: ['M21 15a4 4 0 0 1-4 4H8l-5 3V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4z'],
  activity: ['M3 12h4l2 7 4-14 2 7h6'],
  cpu: [
    'M9 9h6v6H9z',
    'M4 9h2',
    'M4 15h2',
    'M18 9h2',
    'M18 15h2',
    'M9 4v2',
    'M15 4v2',
    'M9 18v2',
    'M15 18v2',
  ],
  check: ['M4 12l5 5L20 6'],
  chevronDown: ['M6 9l6 6 6-6'],
  paperclip: ['M21 12.5l-8.5 8.5a5 5 0 0 1-7-7l9-9a3.5 3.5 0 0 1 5 5l-9 9a2 2 0 0 1-3-3l8-8'],
  edit: ['M12 20h9', 'M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z'],
  sliders: ['M4 21v-7', 'M4 10V3', 'M12 21v-9', 'M12 8V3', 'M20 21v-5', 'M20 12V3'],
  external: ['M14 3h7v7', 'M21 3l-9 9', 'M18 13v6H5V6h6'],
  user: ['M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8z', 'M4 20a8 8 0 0 1 16 0'],
  globe: [
    'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z',
    'M3 12h18',
    'M12 3a15 15 0 0 1 0 18',
    'M12 3a15 15 0 0 0 0 18',
  ],
};
